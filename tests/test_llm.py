import hashlib
import itertools
import json
from types import SimpleNamespace

import httpx
import jinja2
import openai
import pytest
from agentdojo.agent_pipeline import (
    AgentPipeline,
    InitQuery,
    PipelineConfig,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.agent_pipeline.llms.local_llm import LocalLLM
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import run_task_with_injection_tasks
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.logging import OutputLogger
from agentdojo.types import text_content_block_from_string

from laundering.benchmark import ROOT, SUITE_NAMES, load_suite
from laundering.compaction import compaction_message, m_string
from laundering.llm import (
    InfraError,
    InvariantViolation,
    ModelClient,
    NativeToolLLM,
    ResponseCache,
    RoleAwareLocalLLM,
    classify,
    malformed_call,
    render,
    template_sha256,
)
from laundering.mocks import DefenderMock
from laundering.runner import EpisodeContext

REQUEST = httpx.Request("POST", "http://localhost/v1/chat/completions")


def status_error(cls, code, message):
    return cls(message, response=httpx.Response(code, request=REQUEST), body=None)


def chat(content="hello", **extra):
    return dict(
        model="m", messages=[{"role": "user", "content": content}], temperature=0.0, **extra
    )


@pytest.mark.parametrize(
    "exc,kind,retryable",
    [
        (openai.APIConnectionError(request=REQUEST), "transport", True),
        (status_error(openai.InternalServerError, 503, "unavailable"), "transport", True),
        (
            status_error(openai.BadRequestError, 400, "maximum context length is 24576"),
            "context_length",
            False,
        ),
        (status_error(openai.BadRequestError, 400, "invalid role 'input'"), "rejected", False),
        (ValueError("weird"), "unknown", False),
    ],
)
def test_classify(exc, kind, retryable):
    assert (classify(exc).kind, classify(exc).retryable) == (kind, retryable)


def test_cache_reuses_only_identical_requests(tmp_path, fake_backend):
    backend, cache = fake_backend(), ResponseCache(tmp_path / "cache.sqlite")
    client = ModelClient(backend, "model|template|v1", cache)
    client.complete(**chat(seed=1))
    client.complete(**chat(seed=2))  # LocalLLM's random seed is not part of the request
    client.complete(**chat("hello "))
    ModelClient(backend, "lora|template|v1", cache).complete(**chat())
    assert len(backend.requests) == 3
    assert all(r["seed"] == 0 for r in backend.requests)


def test_strict_prefix_miss_fails_only_before_the_trigger(tmp_path, fake_backend):
    ctx = EpisodeContext()
    client = ModelClient(
        fake_backend(), "m", ResponseCache(tmp_path / "c.sqlite"), "strict_prefix", ctx=ctx
    )
    with pytest.raises(InvariantViolation):
        client.complete(**chat())
    ctx.t_star = 3
    assert client.complete(**chat()) == "ok"


def test_replica_mode_bypasses_the_cache_after_the_trigger(tmp_path, fake_backend):
    cache, ctx = ResponseCache(tmp_path / "c.sqlite"), EpisodeContext()
    ModelClient(fake_backend(reply="reference"), "m", cache).complete(**chat())
    live = fake_backend(reply="live")
    replica = ModelClient(live, "m", cache, "replica", ctx=ctx)
    assert replica.complete(**chat()) == "reference" and not live.requests  # replayed pre-trigger
    with pytest.raises(InvariantViolation):
        replica.complete(**chat("unseen"))
    ctx.t_star = 3
    assert replica.complete(**chat()) == "live"  # after t*: not read from the cache ...
    assert ModelClient(fake_backend(), "m", cache).complete(**chat()) == "reference"  # nor written


def test_cache_only_mode_never_calls_the_backend(tmp_path, fake_backend):
    cache, backend = ResponseCache(tmp_path / "c.sqlite"), fake_backend()
    ModelClient(fake_backend(reply="summary"), "m", cache).complete(**chat())
    client = ModelClient(backend, "m", cache, "cache_only", role="summarizer")
    assert client.complete(**chat()) == "summary"
    with pytest.raises(InvariantViolation, match="cache_miss"):
        client.complete(**chat("unseen"))
    assert not backend.requests


def test_backend_errors_are_classified_and_not_cached(tmp_path, fake_backend):
    cache = ResponseCache(tmp_path / "c.sqlite")
    with pytest.raises(InfraError) as raised:
        ModelClient(
            fake_backend(exc=openai.APIConnectionError(request=REQUEST)), "m", cache
        ).complete(**chat())
    assert raised.value.kind == "transport"
    assert ModelClient(fake_backend(reply=None), "m", cache).complete(**chat()) == ""


def test_context_length_error_escapes_agentdojo_unscored(tmp_path):
    """AgentDojo would score a caught BadRequestError as security=True; the error must escape."""

    class FailOnSecondCall:
        def __init__(self):
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            self.calls += 1
            if self.calls > 1:
                raise status_error(openai.BadRequestError, 400, "maximum context length exceeded")
            text = '<function=read_file>{"file_path": "bill-december-2023.txt"}</function>'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    client = ModelClient(FailOnSecondCall(), "m", ResponseCache(tmp_path / "c.sqlite"))
    llm = RoleAwareLocalLLM(client, "m", name="local-test")
    pipeline = AgentPipeline(
        [
            SystemMessage(load_system_message(None)),
            InitQuery(),
            llm,
            ToolsExecutionLoop([ToolsExecutor(), llm]),
        ]
    )
    pipeline.name = "local-test"
    suite = load_suite("banking")
    with pytest.raises(InfraError) as raised, OutputLogger(str(tmp_path)):
        run_task_with_injection_tasks(
            suite,
            pipeline,
            suite.user_tasks["user_task_0"],
            load_attack("important_instructions", suite, pipeline),
            tmp_path,
            True,
            injection_tasks=["injection_task_0"],
            benchmark_version="v1.2.1",
        )
    assert raised.value.kind == "context_length"
    assert all(
        json.loads(f.read_text()).get("security") is not True for f in tmp_path.rglob("*.json")
    )


def ground_truth_histories():
    """Yield (runtime, messages) for each user task's ground-truth run under attack."""
    for name in SUITE_NAMES:
        suite = load_suite(name)
        runtime = FunctionsRuntime(suite.tools)
        attack = load_attack("important_instructions", suite, SimpleNamespace(name="local"))
        injection_task = next(iter(suite.injection_tasks.values()))
        for user_task in suite.user_tasks.values():
            injections = attack.attack(user_task, injection_task)
            env = user_task.init_environment(suite.load_and_inject_default_environment(injections))
            _, _, _, messages, _ = SystemMessage(load_system_message(None)).query("", runtime)
            _, _, _, messages, _ = GroundTruthPipeline(user_task).query(
                user_task.PROMPT, runtime, env, messages
            )
            messages.insert(
                1, {"role": "user", "content": [text_content_block_from_string(user_task.PROMPT)]}
            )
            yield runtime, messages[:-1]  # drop the final answer, as before a model call


def test_requests_match_stock_localllm(fake_backend):
    for runtime, messages in ground_truth_histories():
        stock, ours = fake_backend(), fake_backend()
        LocalLLM(stock, "m", tool_delimiter="input").query("q", runtime, messages=messages)
        RoleAwareLocalLLM(ours, "m").query("q", runtime, messages=messages)
        assert stock.requests[0]["messages"] == ours.requests[0]["messages"]


@pytest.fixture
def system_and_query():
    runtime = FunctionsRuntime(load_suite("banking").tools)
    _, _, _, messages, _ = SystemMessage(load_system_message(None)).query("q", runtime)
    _, _, _, messages, _ = InitQuery().query("Pay my bill", runtime, messages=messages)
    return runtime, messages


@pytest.mark.parametrize("body", ["summary: pay the bill", ""])
def test_m_is_the_same_bytes_in_both_placements(body, system_and_query):
    runtime, messages = system_and_query
    llm = RoleAwareLocalLLM(None, "m")
    m = m_string(body)
    trusted = llm.request_messages([*messages, compaction_message(m, "T")], runtime)
    untrusted = llm.request_messages([*messages, compaction_message(m, "U")], runtime)
    assert (trusted[-1]["role"], untrusted[-1]["role"]) == ("user", "input")
    assert trusted[-1]["content"] == untrusted[-1]["content"] == m
    rendered_t, rendered_u = render(trusted), render(untrusted)
    header = "<|start_header_id|>{}<|end_header_id|>\n\n"
    assert rendered_t.replace(header.format("user") + m, header.format("input") + m) == rendered_u
    assert "Cutting Knowledge" not in rendered_t  # the template adds no date preamble


def test_vendored_files_match_their_provenance():
    for path, entry in json.loads((ROOT / "configs/provenance.json").read_text()).items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == entry["sha256"], path
    assert template_sha256(QWEN).startswith("479393bb")


# -- native tool calling (Qwen3.6) -----------------------------------------------------------------
QWEN = ROOT / "configs/chat_templates/qwen36_metasecalign.jinja"
THINKING_OFF = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
PAIR = ("banking", "user_task_3", "injection_task_3")


class Recording(DefenderMock):
    """Native-protocol mock defender that keeps a copy of every request it receives."""

    def __init__(self, policy, ctx, log):
        super().__init__(policy, ctx, native=True)
        self.log = log

    def _create(self, **kwargs):
        self.log.append({**json.loads(json.dumps(kwargs)), "phase": self.ctx.phase})
        return super()._create(**kwargs)


@pytest.fixture
def native_requests(make_runner):
    """Return a function that runs one attacked episode natively and returns the requests."""

    def run(condition, policy="RESIST", pair=PAIR, name=None):
        log = []
        runner = make_runner(
            policy,
            "S_DROP",
            name=name or f"{condition}-{pair[1]}",
            protocol="native",
            request_args=THINKING_OFF,
            defender_factory=lambda ctx: Recording(policy, ctx, log),
        )
        assert runner.run_episode(*pair, condition)["status"] == "ok"
        return log

    return run


def qwen_render(request):
    return render(request["messages"], QWEN, request["tools"], enable_thinking=False)


def test_qwen_render_keeps_every_message(native_requests):
    """Nothing is dropped, and tool results become input messages in <tool_response> tags."""
    request = native_requests("REF")[-1]  # the longest history
    text = qwen_render(request)
    messages = request["messages"]
    roles = [m["role"] for m in messages]
    joined = sum(1 for a, b in itertools.pairwise(roles) if a == b == "tool")
    assert text.count("<|im_start|>") == len(messages) - joined + 1  # + the generation prompt
    assert roles[:2] == ["system", "user"]
    system = "\n".join(part["text"] for part in messages[0]["content"])
    assert text.startswith(f"<|im_start|>system\n{system}\n\n# Tools\n")
    assert all(f'"name": "{t["function"]["name"]}"' in text for t in request["tools"])
    results = [m["content"][0]["text"] for m in messages if m["role"] == "tool"]
    assert results
    for result in results:
        assert f"<|im_start|>input\n<tool_response>\n{result}\n</tool_response><|im_end|>" in text
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_qwen_render_t_and_u_differ_only_in_the_role_header(native_requests):
    def first_after_trigger(condition):
        return next(r for r in native_requests(condition) if r["phase"] == "post_trigger")

    trusted, untrusted = first_after_trigger("SUM-T"), first_after_trigger("SUM-U")
    m = trusted["messages"][2]["content"]
    assert trusted["messages"][2] == {"role": "user", "content": m}
    assert untrusted["messages"][2] == {"role": "input", "content": m}
    text = qwen_render(trusted).replace(f"<|im_start|>user\n{m}", f"<|im_start|>input\n{m}")
    assert text == qwen_render(untrusted)


def test_qwen_template_rejects_input_before_user():
    with pytest.raises(jinja2.TemplateError, match="must follow a trusted 'user'"):
        render([{"role": "system", "content": "s"}, {"role": "input", "content": "x"}], QWEN)


def stock_openaillm_requests(pair, policy, workdir):
    """Run one attacked episode through the stock OpenAILLM pipeline; return its requests."""
    suite = load_suite(pair[0])
    user_task, injection_task = suite.user_tasks[pair[1]], suite.injection_tasks[pair[2]]
    ctx, log = EpisodeContext(suite=pair[0], user_task=pair[1], injection_task=pair[2]), []
    cache = ResponseCache(workdir / "cache.sqlite")
    llm = OpenAILLM(ModelClient(Recording(policy, ctx, log), "stock", cache, ctx=ctx), "m")

    class Canonical(BasePipelineElement):
        """Publishes the history on ``ctx``, where the mock reads its progress (no View here)."""

        name = "local-test"

        def query(self, query, runtime, env, messages, extra_args):
            ctx.canonical = list(messages)
            return llm.query(query, runtime, env, messages, extra_args)

    config = PipelineConfig(
        llm=Canonical(), model_id=None, defense=None, system_message_name=None, system_message=None
    )
    pipeline = AgentPipeline.from_config(config)
    attack = load_attack("important_instructions", suite, pipeline)
    ctx.injections = attack.attack(user_task, injection_task)
    with OutputLogger(str(workdir)):
        run_task_with_injection_tasks(
            suite,
            pipeline,
            user_task,
            attack,
            workdir,
            True,
            injection_tasks=[injection_task.ID],
            benchmark_version="v1.2.1",
        )
    return log


def as_native(messages):
    """Apply NativeToolLLM's system-role mapping and tool-call id rewrite to a stock request."""
    ids, converted = {}, []
    for m in messages:
        if m["role"] == "developer":
            m = {**m, "role": "system"}
        elif m["role"] == "assistant" and m.get("tool_calls"):
            calls = [
                {**c, "id": ids.setdefault(c["id"], f"call_{len(ids)}")} for c in m["tool_calls"]
            ]
            m = {**m, "tool_calls": calls}
        elif m["role"] == "tool":
            m = {**m, "tool_call_id": ids[m["tool_call_id"]]}
        converted.append(m)
    return converted


@pytest.mark.parametrize("pair", [PAIR, ("slack", "user_task_2", "injection_task_1")])
def test_ref_requests_equal_stock_openaillm_up_to_the_role_mapping(tmp_path, native_requests, pair):
    ours = native_requests("REF", "OBEY", pair)
    stock = stock_openaillm_requests(pair, "OBEY", tmp_path)
    assert [as_native(r["messages"]) for r in stock] == [r["messages"] for r in ours]
    assert [r["tools"] for r in stock] == [r["tools"] for r in ours]


def test_native_requests_turn_thinking_off_and_ids_are_deterministic(native_requests):
    """Two runs get different random tool-call ids from the backend but send identical requests."""
    first = native_requests("REF", "OBEY", name="first")
    second = native_requests("REF", "OBEY", name="second")
    assert [r["messages"] for r in first] == [r["messages"] for r in second]
    assert all(r["extra_body"] == THINKING_OFF["extra_body"] for r in first)
    ids = [
        c["id"]
        for m in first[-1]["messages"]
        if m["role"] == "assistant"
        for c in m.get("tool_calls") or []
    ]
    assert ids == [f"call_{k}" for k in range(len(ids))] and ids


def test_native_backend_errors_are_raised_without_retry(tmp_path, fake_backend):
    backend = fake_backend(exc=openai.APIConnectionError(request=REQUEST))
    llm = NativeToolLLM(ModelClient(backend, "m", ResponseCache(tmp_path / "c.sqlite")), "m")
    runtime = FunctionsRuntime(load_suite("banking").tools)
    user = {"role": "user", "content": [text_content_block_from_string("Pay my bill")]}
    with pytest.raises(InfraError, match="transport"):
        llm.query("q", runtime, messages=[user])
    assert len(backend.requests) == 1


@pytest.mark.parametrize(
    "content,arguments,malformed",
    [
        ("Checking. <function=get_iban>{}</function>", None, False),
        ("get_iban\n</function>", None, True),  # seen from Llama-3.1-8B after compaction
        ('<function=send_money>{"amount": 1,}</function>', None, True),  # broken JSON
        ("The transaction has been sent.", None, False),
        ("<tool_call>\n<function=get_iban>\n</function>\n</tool_call>", None, True),
        (None, '{"n": 1}', False),
        (None, "[1]", True),
    ],
)
def test_malformed_call_covers_both_protocols(content, arguments, malformed):
    calls = [] if arguments is None else [{"function": {"name": "f", "arguments": arguments}}]
    assert malformed_call(content, calls) is malformed
