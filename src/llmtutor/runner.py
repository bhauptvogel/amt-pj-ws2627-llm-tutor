"""Sequential execution of a run plan, with the retry policy and artefact writing.

A plan poses either one config prompt or a task over a dataset. Both paths share the
retry policy, the call records and the manifest; a dataset run makes one call per item
and adds the task's response records for the judge.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from random import uniform
from time import perf_counter, sleep
from typing import Any

from llmtutor import report
from llmtutor.config import ResolvedModel, RunPlan
from llmtutor.types import ErrorKind, Model, ModelError, ModelRequest, ModelResponse

MAX_ATTEMPTS = 3
RETRYABLE = frozenset({ErrorKind.RATE_LIMIT, ErrorKind.TIMEOUT, ErrorKind.PROVIDER})
FATAL = frozenset(
    {ErrorKind.AUTH, ErrorKind.NOT_FOUND, ErrorKind.INVALID_REQUEST, ErrorKind.PAYMENT}
)
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 60.0
MANIFEST_VERSION = 2
SINGLE_CALL_ID = "call-0001"


class RunError(Exception):
    """A valid plan this runner cannot execute."""


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    entry: str
    requested_model: str | None
    status: str
    text: str | None
    error_kind: str | None
    error_message: str | None
    artefact: Path
    counts: dict[str, int] | None = None


def run_plan(plan: RunPlan, runs_root: Path) -> list[RunResult]:
    """Run every model entry in config order; a failed run does not stop its siblings."""

    started = utcnow()
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    results = []
    for resolved in plan.models:
        if plan.task is None:
            results.append(_run_one(plan, resolved, runs_root, stamp, started))
        else:
            results.append(_run_dataset(plan, resolved, runs_root, stamp, started))
    return results


def _run_one(
    plan: RunPlan,
    resolved: ResolvedModel,
    runs_root: Path,
    stamp: str,
    started: datetime,
) -> RunResult:
    entry = resolved.entry
    artefact, run_id, manifest = _new_run(plan, resolved, runs_root, stamp, started, items=None)
    calls_path = artefact / "calls.jsonl"

    prompt = plan.prompt
    if prompt is None:
        raise RunError("a plan without a task must pose a prompt")

    request = ModelRequest(
        messages=prompt.messages(),
        temperature=plan.sampling.temperature,
        max_tokens=plan.sampling.max_tokens,
        seed=plan.sampling.seed,
        stop=plan.sampling.stop,
    )

    try:
        response, error, attempts, ok, errors = _drive(
            resolved.model,
            request,
            calls_path,
            call_id=SINGLE_CALL_ID,
            item_id=None,
        )
    except KeyboardInterrupt:
        _finalise(
            artefact,
            manifest,
            resolved,
            0,
            0,
            0,
            "aborted",
            message="KeyboardInterrupt",
        )
        raise
    except Exception as exc:
        _finalise(
            artefact,
            manifest,
            resolved,
            0,
            0,
            0,
            "aborted",
            message=f"{type(exc).__name__}: {exc}",
        )
        return RunResult(
            run_id=run_id,
            entry=entry.name,
            requested_model=entry.settings.get("model"),
            status="aborted",
            text=None,
            error_kind="aborted",
            error_message=f"{type(exc).__name__}: {exc}",
            artefact=artefact,
        )

    status = "completed" if error is None else "failed"
    _finalise(artefact, manifest, resolved, attempts, ok, errors, status, last_error=error)

    text = response.text if response is not None and status == "completed" else None
    return RunResult(
        run_id=run_id,
        entry=entry.name,
        requested_model=entry.settings.get("model"),
        status=status,
        text=text,
        error_kind=str(error.kind) if error is not None else None,
        error_message=str(error) if error is not None else None,
        artefact=artefact,
    )


def _run_dataset(
    plan: RunPlan,
    resolved: ResolvedModel,
    runs_root: Path,
    stamp: str,
    started: datetime,
) -> RunResult:
    """One call per item, in dataset order, with one response record per answer.

    A failure that exhausts its retries marks that item failed and moves on. Only a
    failure that would repeat for every item (auth, unknown model, bad request, payment)
    stops this model's loop, so one malformed answer never discards the rest of the data.
    """

    entry = resolved.entry
    resolved_task = plan.task
    if resolved_task is None:
        raise RunError("a dataset run must pose a task")
    task = resolved_task.task

    items = task.items()
    if not items:
        raise RunError(f"task {resolved_task.entry.name!r} exposes no items")

    artefact, run_id, manifest = _new_run(
        plan, resolved, runs_root, stamp, started, items=len(items)
    )
    calls_path = artefact / "calls.jsonl"
    responses_path = artefact / "responses.jsonl"

    attempts = 0
    ok = 0
    errors = 0
    responses = 0
    failed = 0
    last_error: ModelError | None = None

    def finish(
        status: str,
        *,
        error: ModelError | None = None,
        message: str | None = None,
    ) -> None:
        if manifest["dataset"] is not None:
            manifest["dataset"]["responses"] = responses
        _finalise(
            artefact,
            manifest,
            resolved,
            attempts,
            ok,
            errors,
            status,
            last_error=error,
            message=message,
        )

    try:
        for number, item in enumerate(items, start=1):
            request = ModelRequest(
                messages=task.messages(item),
                temperature=plan.sampling.temperature,
                max_tokens=plan.sampling.max_tokens,
                seed=plan.sampling.seed,
                stop=plan.sampling.stop,
            )
            response, error, call_attempts, call_ok, call_errors = _drive(
                resolved.model,
                request,
                calls_path,
                call_id=f"call-{number:04d}",
                item_id=item.item_id,
            )
            attempts += call_attempts
            ok += call_ok
            errors += call_errors
            if error is not None:
                failed += 1
                last_error = error
                if error.kind in FATAL:
                    break
                continue
            if response is not None and response.text:
                report.append_call(
                    responses_path,
                    task.record(item, entry.name, response.text),
                )
                responses += 1
    except KeyboardInterrupt:
        finish("aborted", message="KeyboardInterrupt")
        raise
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        finish("aborted", message=message)
        return RunResult(
            run_id=run_id,
            entry=entry.name,
            requested_model=entry.settings.get("model"),
            status="aborted",
            text=None,
            error_kind="aborted",
            error_message=message,
            artefact=artefact,
            counts={"items": len(items), "responses": responses, "failed": failed},
        )

    status = "completed" if last_error is None else "failed"
    finish(status, error=last_error)
    return RunResult(
        run_id=run_id,
        entry=entry.name,
        requested_model=entry.settings.get("model"),
        status=status,
        text=None,
        error_kind=str(last_error.kind) if last_error is not None else None,
        error_message=str(last_error) if last_error is not None else None,
        artefact=artefact,
        counts={"items": len(items), "responses": responses, "failed": failed},
    )


def _new_run(
    plan: RunPlan,
    resolved: ResolvedModel,
    runs_root: Path,
    stamp: str,
    started: datetime,
    *,
    items: int | None,
) -> tuple[Path, str, dict[str, Any]]:
    run_id = f"{stamp}-{plan.path.stem}-{resolved.entry.name}"
    artefact, run_id = report.create_run_dir(runs_root, run_id)
    report.write_config_copy(artefact, plan.raw)
    manifest = _manifest(plan, resolved, run_id, started, items)
    report.write_manifest(artefact / "manifest.json", manifest)
    return artefact, run_id, manifest


def _drive(
    model: Model,
    request: ModelRequest,
    calls_path: Path,
    *,
    call_id: str,
    item_id: str | None,
) -> tuple[ModelResponse | None, ModelError | None, int, int, int]:
    """Make one call with the retry policy; return its response or last error and counts."""

    attempts = 0
    ok = 0
    errors = 0
    response = None
    last_error: ModelError | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        call_started = utcnow()
        started_clock = perf_counter()
        try:
            response = model.generate(request)
        except ModelError as exc:
            error = exc
        except Exception as exc:
            error = ModelError(ErrorKind.BAD_RESPONSE, f"{type(exc).__name__}: {exc}")
        else:
            report.append_call(
                calls_path,
                _call_record(
                    request,
                    attempt,
                    call_started,
                    started_clock,
                    call_id=call_id,
                    item_id=item_id,
                    response=response,
                ),
            )
            attempts += 1
            ok += 1
            return response, None, attempts, ok, errors

        report.append_call(
            calls_path,
            _call_record(
                request,
                attempt,
                call_started,
                started_clock,
                call_id=call_id,
                item_id=item_id,
                error=error,
            ),
        )
        attempts += 1
        errors += 1
        last_error = error

        if error.kind not in RETRYABLE or attempt == MAX_ATTEMPTS:
            break
        sleep(_backoff(attempt, error))

    return None, last_error, attempts, ok, errors


def _backoff(attempt: int, error: ModelError) -> float:
    delay = uniform(0.0, BACKOFF_BASE_S * 2 ** (attempt - 1))
    if error.retry_after is not None and error.retry_after > delay:
        return min(float(error.retry_after), BACKOFF_CAP_S)
    return delay


def _call_record(
    request: ModelRequest,
    attempt: int,
    started: datetime,
    started_clock: float,
    *,
    call_id: str,
    item_id: str | None,
    response: ModelResponse | None = None,
    error: ModelError | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "call_id": call_id,
        "item_id": item_id,
        "attempt": attempt,
        "started_at": _iso(started),
        "duration_ms": round((perf_counter() - started_clock) * 1000),
        "request": report.request_record(request),
    }
    if error is None:
        record["outcome"] = "ok"
        record["response"] = report.response_record(response)
    else:
        record["outcome"] = "error"
        record["error"] = report.error_record(error)
    return record


def _finalise(
    artefact: Path,
    manifest: dict[str, Any],
    resolved: ResolvedModel,
    attempts: int,
    ok_count: int,
    error_count: int,
    status: str,
    *,
    last_error: ModelError | None = None,
    message: str | None = None,
) -> None:
    manifest["status"] = status
    manifest["finished_at"] = _iso(utcnow())
    manifest["counts"] = {"attempts": attempts, "ok": ok_count, "errors": error_count}
    # The adapter learns the digest and daemon version on the first call, so the block is
    # written again here, where it can carry what the run actually ran against.
    manifest["model"] = _model_block(resolved)
    if status == "completed":
        manifest["error"] = None
    elif status == "failed" and last_error is not None:
        manifest["error"] = {
            "kind": str(last_error.kind),
            "status": last_error.status,
            "message": str(last_error),
        }
    else:
        manifest["error"] = {"kind": "aborted", "status": None, "message": message}
    report.write_manifest(artefact / "manifest.json", manifest)


def _manifest(
    plan: RunPlan,
    resolved: ResolvedModel,
    run_id: str,
    started: datetime,
    items: int | None,
) -> dict[str, Any]:
    return {
        "artefact_version": MANIFEST_VERSION,
        "run_id": run_id,
        "status": "running",
        "started_at": _iso(started),
        "finished_at": None,
        "llmtutor_version": report.package_version(),
        "python_version": report.python_version(),
        "git": report.git_info(),
        "config": {"path": str(plan.path), "sha256": plan.sha256},
        "prompt": _prompt_block(plan),
        "task": _task_block(plan),
        "model": _model_block(resolved),
        "sampling": {
            "temperature": plan.sampling.temperature,
            "max_tokens": plan.sampling.max_tokens,
            "seed": plan.sampling.seed,
            "stop": list(plan.sampling.stop),
        },
        "dataset": _dataset_block(plan, items),
        "policy": {
            "max_attempts": MAX_ATTEMPTS,
            "retryable": [
                ErrorKind.RATE_LIMIT.value,
                ErrorKind.TIMEOUT.value,
                ErrorKind.PROVIDER.value,
            ],
            "backoff": {"base_s": BACKOFF_BASE_S, "cap_s": BACKOFF_CAP_S, "jitter": "full"},
        },
        "counts": {"attempts": 0, "ok": 0, "errors": 0},
        "error": None,
    }


def _prompt_block(plan: RunPlan) -> dict[str, Any]:
    """The prompt identity a run posed, from the config or from the task that owns it."""

    if plan.prompt is not None:
        return {"id": plan.prompt.id, "version": plan.prompt.version}
    if plan.task is None:
        raise RunError("a plan poses neither a prompt nor a task")
    return {
        "id": plan.task.task.prompt_id,
        "version": plan.task.task.prompt_version,
    }


def _task_block(plan: RunPlan) -> dict[str, Any] | None:
    if plan.task is None:
        return None
    return {"name": plan.task.entry.name, "settings": dict(plan.task.entry.settings)}


def _dataset_block(plan: RunPlan, items: int | None) -> dict[str, Any] | None:
    if plan.dataset is None:
        return None
    if items is None:
        raise RunError("a dataset run must know how many items it loaded")
    return {
        "path": str(plan.dataset.path),
        "sha256": plan.dataset.sha256,
        "items": items,
        "responses": 0,
    }


def _model_block(resolved: ResolvedModel) -> dict[str, Any]:
    """Provenance of the call: what we asked for, every setting verbatim, and what the adapter
    could attest about the weights behind it.

    The named keys are kept because the evaluation layer reads them; `settings` carries the
    rest, so a setting no reader knows about is recorded rather than dropped.
    """

    settings = dict(resolved.entry.settings)
    timeout_s = getattr(resolved.model, "timeout_s", None)
    if timeout_s is None:
        timeout_s = settings.get("timeout_s")
    base_url = getattr(resolved.model, "base_url", None) or settings.get("base_url")
    return {
        "entry": resolved.entry.name,
        "adapter": resolved.entry.adapter,
        "requested_model": settings.get("model"),
        "base_url": base_url,
        "api_key_env": settings.get("api_key_env"),
        "timeout_s": timeout_s,
        "settings": settings,
        "provenance": _provenance(resolved.model),
    }


def _provenance(model: Model) -> dict[str, Any] | None:
    """Whatever the adapter can attest about the weights, or None when it cannot attest."""

    attested = getattr(model, "provenance", None)
    if not callable(attested):
        return None
    try:
        facts = attested()
    except Exception:
        return None
    return dict(facts) if facts else None


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + f"{value.microsecond // 1000:03d}Z"
