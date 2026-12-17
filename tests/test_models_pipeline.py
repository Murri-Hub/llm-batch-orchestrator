"""Validation (Pydantic) and the pure functional pipeline."""

import dataclasses
import unittest

from pydantic import ValidationError

from llm_batch_orchestrator.errors import MalformedResponseError
from llm_batch_orchestrator.models import (
    Batch,
    EngineConfig,
    FailureRecord,
    LLMRequest,
    LLMResponse,
    TaskType,
)
from llm_batch_orchestrator.pipeline import (
    Document,
    build_batch,
    build_requests,
    compose,
    count_by,
    estimate_tokens,
    normalize_text,
    parse_reply,
    partition,
    prepare_text,
    truncate,
)


def _req(**kw: object) -> LLMRequest:
    base = dict(id="a", provider="fast", task=TaskType.SUMMARY, prompt="hello")
    return LLMRequest(**{**base, **kw})  # type: ignore[arg-type]


class RequestValidationTests(unittest.TestCase):
    def test_prompt_is_stripped(self) -> None:
        self.assertEqual(_req(prompt="  hi  \n").prompt, "hi")

    def test_blank_prompt_has_a_helpful_message(self) -> None:
        with self.assertRaisesRegex(ValidationError, "prompt is empty"):
            _req(prompt="   ")

    def test_control_characters_are_named(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"control characters \['0x0'\]"):
            _req(prompt="ab\x00cd")

    def test_oversize_prompt_reports_actual_and_limit(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"has 20001 characters, the limit is 20000"):
            _req(prompt="x" * 20_001)

    def test_extraction_requires_fields(self) -> None:
        with self.assertRaisesRegex(ValidationError, "needs at least one name"):
            _req(task=TaskType.EXTRACTION)

    def test_extraction_field_names_must_be_snake_case_and_unique(self) -> None:
        with self.assertRaisesRegex(ValidationError, "lower snake_case"):
            _req(task=TaskType.EXTRACTION, fields=("Total Amount",))
        with self.assertRaisesRegex(ValidationError, "duplicate field names"):
            _req(task=TaskType.EXTRACTION, fields=("a", "a"))

    def test_fields_are_forbidden_for_other_tasks(self) -> None:
        with self.assertRaisesRegex(ValidationError, "only valid for extraction"):
            _req(fields=("x",))

    def test_unknown_keys_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            LLMRequest.model_validate(
                {"id": "a", "provider": "p", "task": "summary", "prompt": "x", "temperature": 2}
            )

    def test_request_is_immutable(self) -> None:
        with self.assertRaises(ValidationError):
            _req().prompt = "changed"  # type: ignore[misc]


class BatchAndConfigValidationTests(unittest.TestCase):
    def test_duplicate_ids_are_listed(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"1 duplicated request id\(s\): a"):
            Batch(requests=(_req(), _req()))

    def test_backoff_cap_below_base_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"max_delay \(0.1\) must be >= base_delay"):
            EngineConfig(base_delay=1.0, max_delay=0.1)

    def test_concurrency_must_be_positive(self) -> None:
        with self.assertRaises(ValidationError):
            EngineConfig(max_concurrency=0)

    def test_response_label_must_be_a_known_one(self) -> None:
        with self.assertRaisesRegex(ValidationError, "not one of"):
            LLMResponse(
                request_id="a",
                provider="p",
                task=TaskType.CLASSIFICATION,
                text="x",
                label="banana",
                prompt_tokens=1,
                completion_tokens=1,
                latency_s=0,
                attempts=1,
            )


class PipelineTests(unittest.TestCase):
    def test_functions_are_pure_and_deterministic(self) -> None:
        doc = Document("d1", "  Hello \n  world  ")
        self.assertEqual(build_requests(doc, "fast"), build_requests(doc, "fast"))
        self.assertEqual(doc, Document("d1", "  Hello \n  world  "))  # input untouched

    def test_data_is_immutable(self) -> None:
        doc = Document("d1", "text")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.text = "x"  # type: ignore[misc]
        self.assertIsInstance(build_requests(doc, "fast"), tuple)

    def test_each_document_yields_the_three_tasks(self) -> None:
        requests = build_requests(Document("d1", "some text"), "fast")
        self.assertEqual([r.task for r in requests], list(TaskType))
        self.assertEqual(
            [r.id for r in requests], ["d1:classification", "d1:summary", "d1:extraction"]
        )

    def test_build_batch_assigns_providers_by_index(self) -> None:
        docs = [Document(f"d{i}", "t") for i in range(4)]
        batch = build_batch(docs, lambda i: ("a", "b")[i % 2])
        self.assertEqual([r.provider for r in batch][::3], ["a", "b", "a", "b"])

    def test_compose_runs_left_to_right(self) -> None:
        self.assertEqual(compose(str.strip, str.upper, lambda s: s + "!")("  hi "), "HI!")
        self.assertEqual(prepare_text("a   b \n c"), "a b c")

    def test_normalize_and_truncate(self) -> None:
        self.assertEqual(normalize_text(" a \t b\n"), "a b")
        self.assertEqual(truncate("aaa bbb ccc", 8), "aaa bbb")

    def test_estimate_tokens_is_words_times_coefficient(self) -> None:
        self.assertEqual(estimate_tokens("one two three four", 1.5), 6)
        self.assertEqual(estimate_tokens("   ", 1.5), 0)

    def test_parse_reply_cases(self) -> None:
        cls = _req(task=TaskType.CLASSIFICATION)
        ext = _req(task=TaskType.EXTRACTION, fields=("customer",))
        self.assertEqual(parse_reply(cls, " Invoice ").label, "invoice")
        self.assertEqual(
            dict(parse_reply(ext, '{"customer": "ACME", "x": 1}').extracted or {}),
            {"customer": "ACME"},
        )
        for request, bad in ((cls, "banana"), (ext, "{oops"), (ext, "[1]"), (ext, "{}"), (cls, "")):
            with self.subTest(bad=bad), self.assertRaises(MalformedResponseError):
                parse_reply(request, bad)

    def test_partition_and_count_by(self) -> None:
        ok = LLMResponse(
            request_id="a",
            provider="p",
            task=TaskType.SUMMARY,
            text="t",
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0,
            attempts=1,
        )
        ko = FailureRecord(
            request_id="b",
            provider="p",
            task=TaskType.SUMMARY,
            error_type="Boom",
            message="m",
            transient=False,
            attempts=1,
        )
        successes, failures = partition([ok, ko, ko])
        self.assertEqual((len(successes), len(failures)), (1, 2))
        self.assertEqual(dict(count_by(lambda f: f.error_type, failures)), {"Boom": 2})


if __name__ == "__main__":
    unittest.main()
