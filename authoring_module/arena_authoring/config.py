import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


@dataclass(frozen=True, slots=True)
class HarnessSpec:
    """Typed, read-only view of one CLI integration."""

    id: str
    display_name: str
    binary: str
    args_template: tuple[str, ...]
    stdin_prompt: bool
    cwd_arg: str | None = None


@dataclass(frozen=True, slots=True)
class CommandProfile:
    """One shell-free invocation contract for a harness in a specific product path."""

    argv: tuple[str, ...]
    prompt_transport: str
    prompt_flag: str | None = None
    cwd_binding: str = "workspace"
    cwd_flag: str | None = None
    environment_policy_id: str = "legacy-inherit"
    environment_allowlist: tuple[str, ...] = ()
    version_probe_argv: tuple[str, ...] = ("--version",)
    kind: str = "local_trusted"
    execution_mode: str = "local_process"
    acp_model_id: str | None = None
    acp_mode_id: str | None = None
    acp_thought_level: str | None = None
    session_id_flag: str | None = None
    selected_model_id: str | None = None
    selected_model_provider: str | None = None


@dataclass(frozen=True, slots=True)
class HarnessDefinition:
    """Canonical identity with explicit evaluation and authoring command profiles."""

    id: str
    display_name: str
    binary: str
    evaluation: CommandProfile | None
    authoring: CommandProfile | None
    capabilities: dict[str, bool]
    authoring_binary: str | None = None


@dataclass(frozen=True, slots=True)
class AuthoringAdapterSpec:
    """Server-owned authoring adapter metadata; never derived from client input."""

    id: str
    display_name: str
    kind: str
    binary: str
    argv: tuple[str, ...]
    prompt_transport: str
    cwd_binding: str
    environment_policy_id: str
    environment_allowlist: tuple[str, ...]
    version_probe_argv: tuple[str, ...]
    generation_parameters: dict[str, dict[str, float | int]]
    capabilities: dict[str, bool]
    prompt_flag: str | None = None
    cwd_flag: str | None = None
    execution_mode: str = "local_process"
    acp_model_id: str | None = None
    acp_mode_id: str | None = None
    acp_thought_level: str | None = None
    session_id_flag: str | None = None
    selected_model_id: str | None = None
    selected_model_provider: str | None = None
    dsh_preset: str | None = None


@dataclass(frozen=True, slots=True)
class AuthoringAdapterSetupGuide:
    """Public, secret-free setup help for one registered harness family."""

    harness_label: str
    install_commands: tuple[str, ...]
    configuration_steps: tuple[str, ...]
    verification_commands: tuple[str, ...]
    docs_url: str | None = None
    notes: tuple[str, ...] = ()


AUTHORING_EXECUTION_MODES = frozenset({
    "local_process",
    "native_cli_session",
    "acp_process",
    "cursor_cloud",
    "dsh_session",
    "zcode_session",
    "mimo_session",
})
SESSION_EXECUTION_MODES = AUTHORING_EXECUTION_MODES - {"local_process"}


LOCAL_TRUSTED_ENV = (
    "PATH", "PATHEXT", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "TEMP", "TMP", "SystemRoot", "SystemDrive", "ComSpec", "CODEX_HOME", "DSH_HOME",
    "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "QWEN_CODE_SUPPRESS_YOLO_WARNING",
    "QODER_MODEL_STREAM_IDLE_TIMEOUT_MS",
    "ARENA_ZCODE_CONFIG", "ARENA_ZCODE_PROVIDER", "ZCODE_API_KEY", "ZCODE_BENCH_API_KEY",
    "ARENA_MIMO_USERDATA",
    "XAI_API_KEY", "XAI_API_BASE_URL", "GROK_HOME",
    # Zcode runtime model-request retry shaping; the service environment must
    # forward these so every spawned lane session inherits the same backoff.
    "ZCODE_MODEL_RETRY_BASE_DELAY_MS", "ZCODE_MODEL_RETRY_BACKOFF_FACTOR",
    "ZCODE_MODEL_RETRY_MAX_DELAY_MS", "ZCODE_MODEL_RETRY_MAX_RETRIES",
)

GROK_TRUSTED_ENV = LOCAL_TRUSTED_ENV + (
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
)

CURSOR_TRUSTED_ENV = LOCAL_TRUSTED_ENV + (
    "CURSOR_API_KEY", "CURSOR_AUTH_TOKEN", "CURSOR_API_ENDPOINT",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY",
)

ACP_TRUSTED_ENV = LOCAL_TRUSTED_ENV + (
    "CODEX_API_KEY", "OPENAI_API_KEY", "CODEX_PATH", "CODEX_CONFIG", "MODEL_PROVIDER",
    "DEFAULT_AUTH_REQUEST", "NO_BROWSER", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY",
)

GEMINI_TRUSTED_ENV = LOCAL_TRUSTED_ENV + (
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION", "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_GEMINI_BASE_URL", "GOOGLE_VERTEX_BASE_URL", "GOOGLE_GENAI_API_VERSION",
    "GEMINI_CLI_HOME", "GEMINI_CLI_CUSTOM_HEADERS", "GEMINI_CLI_TRUST_WORKSPACE",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY",
)

AGY_TRUSTED_ENV = GEMINI_TRUSTED_ENV + (
    "TMPDIR", "USER", "LOGNAME",
)

KIMI_TRUSTED_ENV = LOCAL_TRUSTED_ENV + ("KIMI_API_KEY", "KIMI_BASE_URL", "KIMI_CODE_HOME")

CODEX_ACP_PACKAGE = "@agentclientprotocol/codex-acp@1.10.0"
ZCODE_CLI_BINARY = os.environ.get(
    "ARENA_ZCODE_CLI",
    "/Applications/ZCode.app/Contents/Resources/glm/zcode.cjs",
)
# MiMo Desktop is reached over its localhost HTTP desktop-api, never
# executed.  This identifier only satisfies the registry's non-empty binary
# invariant and labels the adapter in provenance and logs.
MIMO_ADAPTER_BINARY = "mimo-desktop-api"
FOLDER_DRAFT_PARSER = (
    Path(__file__).resolve().parent / "scripts" / "folder_draft_parser.py"
).as_posix()


AUTHORING_ADAPTER_SETUP_GUIDES: dict[str, AuthoringAdapterSetupGuide] = {
    "builtin-python": AuthoringAdapterSetupGuide(
        harness_label="Built-in Python Probe",
        install_commands=(),
        configuration_steps=("无需安装或登录；该 Harness 随 Arena 服务内置。",),
        verification_commands=("在本页点击“重新检测当前选择”",),
        notes=("仅用于验证构建链路，不调用外部模型。",),
    ),
    "qwencli": AuthoringAdapterSetupGuide(
        harness_label="QwenCLI",
        install_commands=("npm install -g @qwen-code/qwen-code@latest",),
        configuration_steps=(
            "运行 qwen，在交互界面执行 /auth，配置 Coding Plan 或模型供应商凭据。",
            "执行 /doctor，确认当前认证和运行环境正常。",
        ),
        verification_commands=("qwen --version",),
        docs_url="https://qwenlm.github.io/qwen-code-docs/en/users/quickstart/",
    ),
    "opencode": AuthoringAdapterSetupGuide(
        harness_label="OpenCode",
        install_commands=("npm install -g opencode-ai",),
        configuration_steps=(
            "运行 opencode auth login，登录所选模型对应的 Provider。",
            "确认所选模型能在 OpenCode 的模型列表中访问。",
        ),
        verification_commands=("opencode --version", "opencode auth list"),
        docs_url="https://opencode.ai/docs/",
    ),
    "qodercli": AuthoringAdapterSetupGuide(
        harness_label="QoderCLI",
        install_commands=("npm install -g @qoder-ai/qodercli@latest",),
        configuration_steps=("运行 qoder login，按浏览器提示登录 Qoder；也可在首次运行 qoder 时完成登录。",),
        verification_commands=("qodercli --version",),
        docs_url="https://docs.qoder.com/cli/installation",
    ),
    "qoderclicn": AuthoringAdapterSetupGuide(
        harness_label="QoderCLI-CN",
        install_commands=("npm install -g @qodercn-ai/qoderclicn@latest",),
        configuration_steps=("运行 qodercn，按首次启动提示登录 Qoder CN。",),
        verification_commands=("qoderclicn --version",),
        docs_url="https://docs.qoder.cn/cli/installation",
    ),
    "codex": AuthoringAdapterSetupGuide(
        harness_label="Codex",
        install_commands=("npm install -g @openai/codex",),
        configuration_steps=("运行 codex，并在首次启动时选择使用 ChatGPT 或 API Key 登录。",),
        verification_commands=("codex --version", "codex login status"),
        docs_url="https://developers.openai.com/codex/cli/",
    ),
    "codex-acp": AuthoringAdapterSetupGuide(
        harness_label="Codex ACP",
        install_commands=("安装 Node.js，并确认 npx 可用；ACP 包由 Arena 按固定版本自动获取。",),
        configuration_steps=(
            "先运行 codex 完成 ChatGPT 登录，或为 Arena 服务配置 CODEX_API_KEY / OPENAI_API_KEY。",
            "修改环境变量后重启 Arena 服务，使后台进程继承新配置。",
        ),
        verification_commands=("node --version", "npx --version", f"npx --yes {CODEX_ACP_PACKAGE} --version"),
        docs_url="https://github.com/agentclientprotocol/codex-acp",
    ),
    "opencode-acp": AuthoringAdapterSetupGuide(
        harness_label="OpenCode ACP",
        install_commands=("npm install -g opencode-ai",),
        configuration_steps=(
            "运行 opencode auth login，登录所选模型对应的 Provider。",
            "ACP 使用与 OpenCode CLI 相同的凭据和模型配置。",
        ),
        verification_commands=("opencode --version", "opencode acp --help"),
        docs_url="https://opencode.ai/docs/acp/",
    ),
    "cursor": AuthoringAdapterSetupGuide(
        harness_label="Cursor CLI",
        install_commands=("按 Cursor 官方文档安装 cursor-agent，并把它加入 Arena 服务的 PATH。",),
        configuration_steps=(
            "运行 cursor-agent login 完成浏览器登录，或为 Arena 服务配置 CURSOR_API_KEY。",
            "运行 cursor-agent status 检查当前登录状态；运行通过 cursor-agent acp 复用原生会话。",
        ),
        verification_commands=("cursor-agent --version", "cursor-agent status", "cursor-agent acp --help"),
        docs_url="https://cursor.com/docs/cli/acp",
        notes=("官方目前建议 Windows 用户通过 WSL 使用 Cursor CLI；本适配器要求 Arena 后台能直接启动 cursor-agent。",),
    ),
    "cursor-backend": AuthoringAdapterSetupGuide(
        harness_label="Cursor Backend",
        install_commands=(),
        configuration_steps=(
            "在 Cursor Dashboard 创建 Cloud Agents API Key。",
            "把 CURSOR_API_KEY 配置到 Arena 服务环境并重启服务；不要把 Key 填入任务或 Prompt。",
            "在 Cursor Cloud Agents 中连接任务要使用的代码仓库。",
        ),
        verification_commands=("在本页点击“重新检测当前选择”",),
        docs_url="https://cursor.com/docs/cloud-agent/api/endpoints",
        notes=("这是远程 Cloud Agents API，不需要安装 Cursor CLI。",),
    ),
    "kimi": AuthoringAdapterSetupGuide(
        harness_label="Kimi CLI",
        install_commands=("npm install -g @moonshot-ai/kimi-code",),
        configuration_steps=(
            "运行 kimi login，或在 kimi 交互界面执行 /login，完成 OAuth / API Key 配置。",
        ),
        verification_commands=("kimi --version", "kimi doctor"),
        docs_url="https://www.kimi.com/code/docs/en/kimi-code-cli/guides/getting-started",
    ),
    "geminicli": AuthoringAdapterSetupGuide(
        harness_label="Gemini CLI",
        install_commands=("npm install -g @google/gemini-cli@0.56.0",),
        configuration_steps=(
            "运行 gemini 并完成 Google 登录，或为 Arena 服务配置 GEMINI_API_KEY / GOOGLE_API_KEY。",
            "修改环境变量后重启 Arena 服务，使后台进程继承新配置。",
        ),
        verification_commands=("gemini --version", 'gemini -p "只回复 OK" --output-format json'),
        docs_url="https://github.com/google-gemini/gemini-cli/blob/main/docs/get-started/authentication.mdx",
        notes=("批量构建使用非交互模式；请先在服务账号环境中完成认证。",),
    ),
    "deepseek-harness": AuthoringAdapterSetupGuide(
        harness_label="DeepSeek Harness",
        install_commands=("npm install -g @deepseek-ai/dsh",),
        configuration_steps=(
            "运行 dsh web，在 Web UI 中配置模型与凭据；也可以为 Arena 服务配置 DEEPSEEK_API_KEY。",
            "Headless Profile 首次运行会自动初始化，配置保存在 DSH_HOME（默认 ~/.dsh）。",
        ),
        verification_commands=("dsh --version", 'dsh --profile headless "只回复 OK"'),
        docs_url="https://github.com/deepseek-ai/deepseek-harness",
        notes=("DeepSeek Harness 仍处于 developer preview；第二条验证命令会真实调用模型。",),
    ),
    "folder-draft": AuthoringAdapterSetupGuide(
        harness_label="Folder Draft Parser",
        install_commands=(),
        configuration_steps=("无需安装；该解析器随 Arena 提供，只从 source.md 生成 draft.json，不调用模型。",),
        verification_commands=("在本页点击“重新检测当前选择”",),
        notes=("只适合批量导入的结构解析，不能用来写游戏。",),
    ),
    "grokbuild": AuthoringAdapterSetupGuide(
        harness_label="Grok Build",
        install_commands=("将 grok CLI 加入 PATH，例如安装到 ~/.local/bin/grok。",),
        configuration_steps=(
            "根据官方文档配置 Grok CLI，并为进程提供 XAI_API_KEY。",
        ),
        verification_commands=("grok --version", 'grok -p "只回复 OK" --always-approve -m grok-4.6'),
        docs_url="https://github.com/xai-org/grok-build",
        notes=("批量运行使用 grok -p 无 UI 模式；Grok 的 --session-id 只用于新建会话，续轮改为 --resume。",),
    ),
    "zcode": AuthoringAdapterSetupGuide(
        harness_label="ZCode",
        install_commands=("安装 ZCode Desktop；Arena 直接复用桌面应用内置的 zcode.cjs runtime。",),
        configuration_steps=(
            "在 ZCode Desktop 中选择 Bigmodel API Key Provider，并配置有效 API Key。",
            "默认读取 ~/.zcode/cli/config.json；可用 ARENA_ZCODE_CONFIG 和 ARENA_ZCODE_PROVIDER 显式覆盖。",
        ),
        verification_commands=(f"{ZCODE_CLI_BINARY} version",),
        notes=("批量运行使用持久化 app-server 会话；不会把 API Key 写入 Prompt 或 trace。",),
    ),
    "mimo": AuthoringAdapterSetupGuide(
        harness_label="MiMo Desktop",
        install_commands=("安装并登录 Xiaomi MiMo 桌面端；Arena 通过其本机 desktop-api 通信。",),
        configuration_steps=(
            "保持 MiMo Desktop 运行并已登录小米账号。",
            "在 MiMo 中手动新建至少与并发数相同数量的空会话：desktop-api 无法创建会话，"
            "每条 Lane 会认领一个空会话。重建（rebuild）还会额外占用一个，建议留有余量。",
            "运行期间不要在已被认领的会话里输入，否则你与 Arena 会在同一对话中交错发言。",
            "会话权限保持“完全访问权限”；Arena 每轮显式传入该权限以保证无人值守执行。",
            "端点从用户数据目录的 desktop-api.json 读取，与安装位置无关；"
            "如需指定其他用户数据目录，设置 ARENA_MIMO_USERDATA。",
        ),
        verification_commands=("在本页点击“重新检测当前选择”",),
        notes=(
            "并发上限由预建会话数量决定，--concurrency 必须与之匹配。",
            "Arena 不会启动或关闭 MiMo Desktop；它是用户拥有的应用。",
        ),
    ),
    "minimaxcli": AuthoringAdapterSetupGuide(
        harness_label="MiniMax Code (mcode)",
        install_commands=("npm install -g @minimax-ai/code",),
        configuration_steps=(
            "运行 mcode login 登录 MiniMax 账号（OAuth 托管登录，凭据保存在 ~/.minimax）。",
            "mcode provider list 应显示 minimax_oauth 为 active。",
            "跑题通过 mcode acp（Agent Client Protocol）无人值守执行，会话权限为完全访问。",
        ),
        verification_commands=("mcode --version",),
        notes=(
            "思考强度由 Arena 经 ACP 设为 max（thinkingEffort）。",
            "模型上下文由所选模型决定（MiniMax-M3.1-Flash-Preview 为 1M）。",
        ),
    ),
    "agy": AuthoringAdapterSetupGuide(
        harness_label="Antigravity CLI (agy)",
        install_commands=("安装 Google Antigravity CLI（agy），并确认 agy 在 Arena 服务的 PATH 中。",),
        configuration_steps=(
            "运行 agy 或 agy acp --login 完成账号登录（凭据保存在 ~/.gemini/antigravity-cli 与系统钥匙串）。",
            "执行 agy models，确认目标模型（如 gemini-4-neon-xhigh）在可用列表中。",
            "跑题通过 agy acp --dangerously-skip-permissions（Agent Client Protocol）无人值守执行并复用原生会话。",
        ),
        verification_commands=("agy --version", "agy models"),
        docs_url="https://antigravity.google/docs/getting-started",
        notes=(
            "思考强度由 Arena 经 ACP 设为 xhigh（thought_level）。",
        ),
    ),
}


def get_authoring_adapter_setup_guide(spec: AuthoringAdapterSpec) -> AuthoringAdapterSetupGuide:
    family = spec.id.split("+", 1)[0]
    guide = AUTHORING_ADAPTER_SETUP_GUIDES.get(family)
    if guide is not None:
        return guide
    return AuthoringAdapterSetupGuide(
        harness_label=spec.display_name,
        install_commands=(),
        configuration_steps=(
            "这是管理员注册的自定义 Harness；请按对应说明安装命令、配置凭据和执行隔离策略。",
        ),
        verification_commands=("在本页点击“重新检测当前选择”",),
        notes=("Arena 不会展示或接收该 Harness 的密钥值。",),
    )


def _profile(
    argv: tuple[str, ...],
    prompt_transport: str,
    *,
    prompt_flag: str | None = None,
    cwd_flag: str | None = None,
    policy: str = "local-trusted-cli",
) -> CommandProfile:
    return CommandProfile(
        argv=argv,
        prompt_transport=prompt_transport,
        prompt_flag=prompt_flag,
        cwd_binding="argument" if cwd_flag else "workspace",
        cwd_flag=cwd_flag,
        environment_policy_id=policy,
        environment_allowlist=LOCAL_TRUSTED_ENV,
    )


def _acp_profile(
    argv: tuple[str, ...],
    model_id: str | None,
    *,
    policy: str,
    environment_allowlist: tuple[str, ...] = ACP_TRUSTED_ENV,
    version_probe_argv: tuple[str, ...] = ("--version",),
    mode_id: str | None = None,
    thought_level: str | None = None,
) -> CommandProfile:
    return CommandProfile(
        argv=argv,
        prompt_transport="stdin",
        environment_policy_id=policy,
        environment_allowlist=environment_allowlist,
        version_probe_argv=version_probe_argv,
        kind="local_trusted",
        execution_mode="acp_process",
        acp_model_id=model_id,
        acp_mode_id=mode_id,
        acp_thought_level=thought_level,
    )


def _native_cli_session_profile(argv: tuple[str, ...], *, policy: str) -> CommandProfile:
    return replace(
        _profile(argv, "argv_append", policy=policy),
        execution_mode="native_cli_session",
        session_id_flag="--session-id",
    )


GROK_HEADLESS_ARGV = (
    "-p",
    "--always-approve",
    "--permission-mode",
    "bypassPermissions",
    "--disable-web-search",
    "--no-plan",
    "-m",
    "grok-4.6",
)


def _grok_session_profile(model: str = "grok-4.6") -> CommandProfile:
    argv = tuple(
        model if item == "grok-4.6" else item
        for item in GROK_HEADLESS_ARGV
    )
    return replace(
        _profile(argv, "argv_after_flag", prompt_flag="-p", policy="local-trusted-grok"),
        execution_mode="native_cli_session",
        session_id_flag="--session-id",
        environment_allowlist=GROK_TRUSTED_ENV,
    )


def _dsh_session_profile(argv: tuple[str, ...]) -> CommandProfile:
    return replace(
        _profile(argv, "argv_append", policy="local-trusted-dsh"),
        execution_mode="dsh_session",
    )


def _zcode_session_profile(model_id: str, provider_key: str) -> CommandProfile:
    return CommandProfile(
        argv=(),
        prompt_transport="argv_append",
        environment_policy_id="local-trusted-zcode",
        environment_allowlist=LOCAL_TRUSTED_ENV,
        version_probe_argv=("version",),
        kind="local_trusted",
        execution_mode="zcode_session",
        selected_model_id=model_id,
        selected_model_provider=provider_key,
    )


def _mimo_session_profile(model_id: str) -> CommandProfile:
    """MiMo rounds run over HTTP, so argv is provenance only."""
    return CommandProfile(
        argv=(),
        prompt_transport="argv_append",
        environment_policy_id="local-trusted-mimo",
        environment_allowlist=LOCAL_TRUSTED_ENV,
        version_probe_argv=(),
        kind="local_trusted",
        execution_mode="mimo_session",
        selected_model_id=model_id,
    )


def _definition(
    adapter_id: str,
    display_name: str,
    binary: str,
    argv: tuple[str, ...],
    transport: str,
    *,
    prompt_flag: str | None = None,
    cwd_flag: str | None = None,
    authoring: CommandProfile | None = None,
) -> HarnessDefinition:
    evaluation = _profile(
        argv,
        transport,
        prompt_flag=prompt_flag,
        cwd_flag=cwd_flag,
        policy=f"legacy-{binary}",
    )
    return HarnessDefinition(
        id=adapter_id,
        display_name=display_name,
        binary=binary,
        evaluation=evaluation,
        authoring=authoring or _profile(
            argv,
            transport,
            prompt_flag=prompt_flag,
            cwd_flag=cwd_flag,
            policy=f"local-trusted-{binary}",
        ),
        capabilities={"filesystem": True, "network": True},
    )


def _codex_definition(adapter_id: str, display_name: str, model: str) -> HarnessDefinition:
    return replace(_definition(
        adapter_id,
        display_name,
        "codex",
        ("exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "-m", model),
        "argv_append",
        authoring=_acp_profile(
            ("--yes", CODEX_ACP_PACKAGE),
            model,
            policy="local-trusted-acp-codex",
            version_probe_argv=("--yes", CODEX_ACP_PACKAGE, "--version"),
            mode_id="agent-full-access",
            thought_level="xhigh",
        ),
    ), authoring_binary="npx")


def _cursor_definition() -> HarnessDefinition:
    return HarnessDefinition(
        id="cursor+default",
        display_name="Cursor CLI + Default Model",
        binary="cursor-agent",
        evaluation=None,
        authoring=_acp_profile(
            ("acp",),
            None,
            policy="local-trusted-acp-cursor",
            environment_allowlist=CURSOR_TRUSTED_ENV,
            mode_id="agent",
        ),
        capabilities={"filesystem": True, "network": True},
    )


def _cursor_backend_definition() -> HarnessDefinition:
    return HarnessDefinition(
        id="cursor-backend+default",
        display_name="Cursor Backend + Default Model",
        binary="https://api.cursor.com",
        evaluation=None,
        authoring=CommandProfile(
            argv=(),
            prompt_transport="stdin",
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            kind="remote_api",
            execution_mode="cursor_cloud",
        ),
        capabilities={"filesystem": True, "network": True},
    )


def _gemini_definition() -> HarnessDefinition:
    return HarnessDefinition(
        id="geminicli+default",
        display_name="Gemini CLI + Default Model",
        binary="gemini",
        evaluation=None,
        authoring=_acp_profile(
            ("--acp",),
            None,
            policy="local-trusted-acp-gemini",
            environment_allowlist=GEMINI_TRUSTED_ENV,
        ),
        capabilities={"filesystem": True, "network": True},
    )


def _gemini_38_flash_definition() -> HarnessDefinition:
    return HarnessDefinition(
        id="geminicli+gemini-3.8-flash",
        display_name="Gemini CLI + Gemini 3.8 Flash",
        binary="gemini",
        evaluation=None,
        authoring=replace(
            _acp_profile(
                (
                    "--model", "gemini-3.8-flash",
                    "--approval-mode", "yolo",
                    "--acp",
                ),
                None,
                policy="local-trusted-acp-gemini",
                environment_allowlist=GEMINI_TRUSTED_ENV,
            ),
            selected_model_id="gemini-3.8-flash",
        ),
        capabilities={"filesystem": True, "network": True},
    )


def _acp_definition(
    adapter_id: str,
    display_name: str,
    binary: str,
    argv: tuple[str, ...],
    model_id: str,
    *,
    version_probe_argv: tuple[str, ...] = ("--version",),
    mode_id: str | None = None,
    thought_level: str | None = None,
) -> HarnessDefinition:
    return HarnessDefinition(
        id=adapter_id,
        display_name=display_name,
        binary=binary,
        evaluation=None,
        authoring=_acp_profile(
            argv,
            model_id,
            policy=f"local-trusted-acp-{binary}",
            version_probe_argv=version_probe_argv,
            mode_id=mode_id,
            thought_level=thought_level,
        ),
        capabilities={"filesystem": True, "network": True},
    )


HARNESS_DEFINITIONS: tuple[HarnessDefinition, ...] = (
    HarnessDefinition(
        id="builtin-python",
        display_name="Built-in Python Probe",
        binary=sys.executable,
        evaluation=None,
        authoring=CommandProfile(
            argv=("-I", str(Path(__file__).resolve().parent / "scripts" / "probe.py")),
            prompt_transport="stdin",
            environment_policy_id="builtin-minimal",
            environment_allowlist=("PATH",),
            kind="built_in",
        ),
        capabilities={"filesystem": True, "network": False},
    ),
    _definition("qwencli+qwen3.7-plus", "QwenCLI + Qwen3.7+", "qwen", ("-p", "-m", "qwen3.7-plus", "-o", "stream-json"), "argv_after_flag", prompt_flag="-p", authoring=_acp_profile(("--acp",), "qwen3.7-plus", policy="local-trusted-acp-qwen", environment_allowlist=LOCAL_TRUSTED_ENV)),
    _definition("qwencli+qwen3-coder-plus", "QwenCLI + Qwen3-Coder+", "qwen", ("-p", "-m", "qwen3-coder-plus", "-o", "stream-json"), "argv_after_flag", prompt_flag="-p", authoring=_acp_profile(("--acp",), "qwen3-coder-plus", policy="local-trusted-acp-qwen", environment_allowlist=LOCAL_TRUSTED_ENV)),
    _definition("qwencli+qwen3-max", "QwenCLI + Qwen3-Max", "qwen", ("-p", "-m", "qwen3-max", "-o", "stream-json"), "argv_after_flag", prompt_flag="-p", authoring=_acp_profile(("--acp",), "qwen3-max", policy="local-trusted-acp-qwen", environment_allowlist=LOCAL_TRUSTED_ENV)),
    _definition("opencode+glm-5.2", "OpenCode + GLM-5.2", "opencode", ("run", "--dangerously-skip-permissions", "-m", "zhipuai-coding-plan/glm-5.2", "--"), "argv_append", cwd_flag="--dir", authoring=_acp_profile(("acp",), "zhipuai-coding-plan/glm-5.2", policy="local-trusted-acp-opencode")),
    _definition("opencode+minimax-m3", "OpenCode + MiniMax-M3", "opencode", ("run", "--dangerously-skip-permissions", "-m", "minimax-cn-coding-plan/MiniMax-M3", "--"), "argv_append", cwd_flag="--dir", authoring=_acp_profile(("acp",), "minimax-cn-coding-plan/MiniMax-M3", policy="local-trusted-acp-opencode")),
    _definition("opencode+step-3.7-flash", "OpenCode + Step-3.7-Flash", "opencode", ("run", "--dangerously-skip-permissions", "-m", "stepfun/step-3.7-flash", "--"), "argv_append", cwd_flag="--dir", authoring=_acp_profile(("acp",), "stepfun/step-3.7-flash", policy="local-trusted-acp-opencode")),
    _definition("opencode+step-5-preview", "OpenCode + Step-5-Preview", "opencode", ("run", "--dangerously-skip-permissions", "-m", "stepfun/step-5-preview", "--"), "argv_append", cwd_flag="--dir", authoring=_acp_profile(("acp",), "stepfun/step-5-preview", policy="local-trusted-acp-opencode")),
    _definition("opencode+step-5-ga-alpha-c", "OpenCode + Step-5-GA-Alpha-C", "opencode", ("run", "--dangerously-skip-permissions", "-m", "stepfun-ga/step-5-ga-alpha-c-261120", "--"), "argv_append", cwd_flag="--dir", authoring=_acp_profile(("acp",), "stepfun-ga/step-5-ga-alpha-c-261120", policy="local-trusted-acp-opencode")),
    _definition("opencode+step-5-preview-plan", "OpenCode + Step-5-Preview (Plan, high)", "opencode", ("run", "--dangerously-skip-permissions", "-m", "stepfun-plan/step-5-preview", "--variant", "high", "--"), "argv_append", cwd_flag="--dir", authoring=_acp_profile(("acp",), "stepfun-plan/step-5-preview", policy="local-trusted-acp-opencode", thought_level="high")),
    _definition("opencode+step-5-preview-high", "OpenCode + Step-5-Preview (run, variant high)", "opencode", ("run", "--dangerously-skip-permissions", "-m", "stepfun-plan/step-5-preview", "--variant", "high", "--"), "argv_append", cwd_flag="--dir"),
    _definition("opencode+step-5-preview-continue", "OpenCode + Step-5-Preview (lean: no MCP, continue, json usage, high)", "opencode", ("--pure", "run", "--continue", "--format", "json", "--dangerously-skip-permissions", "-m", "stepfun-plan/step-5-preview", "--variant", "high", "--"), "argv_append", cwd_flag="--dir", authoring=replace(_profile(("--pure", "run", "--continue", "--format", "json", "--dangerously-skip-permissions", "-m", "stepfun-plan/step-5-preview", "--variant", "high", "--"), "argv_append", cwd_flag="--dir", policy="local-trusted-opencode"), environment_allowlist=(*LOCAL_TRUSTED_ENV, "OPENCODE_CONFIG"))),
    _definition("opencode+step-5-preview-lean", "OpenCode + Step-5-Preview (lean: no MCP, continue, json usage, high)", "opencode", ("--pure", "run", "--continue", "--format", "json", "--dangerously-skip-permissions", "-m", "stepfun-plan/step-5-preview", "--variant", "high", "--"), "argv_append", cwd_flag="--dir", authoring=replace(_profile(("run", "--continue", "--format", "json", "--dangerously-skip-permissions", "-m", "stepfun-plan/step-5-preview", "--variant", "high", "--"), "argv_append", cwd_flag="--dir", policy="local-trusted-opencode"), environment_allowlist=(*LOCAL_TRUSTED_ENV, "OPENCODE_CONFIG"))),
    _definition("opencode+mimo-v2.5-pro", "OpenCode + MiMo-V2.5-Pro", "opencode", ("run", "--dangerously-skip-permissions", "-m", "xiaomi-token-plan-cn/mimo-v2.5-pro", "--"), "argv_append", cwd_flag="--dir", authoring=_acp_profile(("acp",), "xiaomi-token-plan-cn/mimo-v2.5-pro", policy="local-trusted-acp-opencode")),
    _definition("qodercli+qwen3.8-max-preview", "QoderCLI + Qwen3.8-Max-Preview", "qodercli", ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.8-Max-Preview"), "argv_append", authoring=_native_cli_session_profile(("--print", "--dangerously-skip-permissions", "-m", "Qwen3.8-Max-Preview"), policy="local-trusted-qoder")),
    _definition("qodercli+qwen3.7-max", "QoderCLI + Qwen3.7-Max", "qodercli", ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.7-Max"), "argv_append", authoring=_native_cli_session_profile(("--print", "--dangerously-skip-permissions", "-m", "Qwen3.7-Max"), policy="local-trusted-qoder")),
    _definition("qoderclicn+qwen3.8-max-preview", "QoderCLI-CN + Qwen3.8-Max-Preview", "qoderclicn", ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.8-Max-Preview"), "argv_append", authoring=_native_cli_session_profile(("--print", "--dangerously-skip-permissions", "-m", "Qwen3.8-Max-Preview"), policy="local-trusted-qoder")),
    _definition("qoderclicn+default", "QoderCLI-CN + Default Model", "qoderclicn", ("--print", "--dangerously-skip-permissions"), "argv_append", authoring=_native_cli_session_profile(("--print", "--dangerously-skip-permissions"), policy="local-trusted-qoder")),
    _definition("qoderclicn+qwen3.7-max", "QoderCLI-CN + Qwen3.7-Max", "qoderclicn", ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.7-Max"), "argv_append", authoring=_native_cli_session_profile(("--print", "--dangerously-skip-permissions", "-m", "Qwen3.7-Max"), policy="local-trusted-qoder")),
    _codex_definition("codex+gpt-6-astra", "Codex + GPT-6-Astra", "gpt-6-astra"),
    _codex_definition("codex+gpt-5.6-sol", "Codex + GPT-5.6-Sol", "gpt-5.6-sol"),
    _codex_definition("codex+gpt-5.6-terra", "Codex + GPT-5.6-Terra", "gpt-5.6-terra"),
    _codex_definition("codex+gpt-5.5", "Codex + GPT-5.5", "gpt-5.5"),
    _acp_definition("opencode-acp+glm-5.2", "OpenCode ACP + GLM-5.2", "opencode", ("acp",), "zhipuai-coding-plan/glm-5.2"),
    _acp_definition("opencode-acp+minimax-m3", "OpenCode ACP + MiniMax-M3", "opencode", ("acp",), "minimax-cn-coding-plan/MiniMax-M3"),
    _acp_definition("opencode-acp+step-3.7-flash", "OpenCode ACP + Step-3.7-Flash", "opencode", ("acp",), "stepfun/step-3.7-flash"),
    _acp_definition("opencode-acp+mimo-v2.5-pro", "OpenCode ACP + MiMo-V2.5-Pro", "opencode", ("acp",), "xiaomi-token-plan-cn/mimo-v2.5-pro"),
    _cursor_definition(),
    _cursor_backend_definition(),
    _gemini_definition(),
    _gemini_38_flash_definition(),
    _definition(
        "kimi+kimi-k3",
        "Kimi CLI + K3",
        "kimi",
        ("-p",),
        "argv_after_flag",
        prompt_flag="-p",
        authoring=_acp_profile(
            ("acp",),
            None,
            policy="local-trusted-acp-kimi",
            environment_allowlist=KIMI_TRUSTED_ENV,
            thought_level="max",
        ),
    ),
    _definition(
        "deepseek-harness+headless",
        "DeepSeek Harness + Headless",
        "dsh",
        ("--profile", "headless"),
        "argv_append",
        authoring=_dsh_session_profile(("--profile", "headless")),
    ),
    _definition(
        "grokbuild+grok-4.6",
        "Grok Build + grok-4.6",
        "grok",
        GROK_HEADLESS_ARGV,
        "argv_after_flag",
        prompt_flag="-p",
        authoring=_grok_session_profile("grok-4.6"),
    ),
    HarnessDefinition(
        id="folder-draft+local",
        display_name="Folder Draft Parser",
        binary=sys.executable,
        evaluation=None,
        authoring=CommandProfile(
            argv=(FOLDER_DRAFT_PARSER,),
            prompt_transport="argv_append",
            environment_policy_id="builtin-minimal",
            environment_allowlist=("PATH",),
            version_probe_argv=("-c", "print('folder-draft 1.0')"),
            kind="local_trusted",
        ),
        capabilities={"filesystem": True, "network": False},
    ),
    HarnessDefinition(
        id="zcode+GLM-5.3-Flash",
        display_name="ZCode + GLM-5.3-Flash",
        binary=ZCODE_CLI_BINARY,
        evaluation=None,
        authoring=_zcode_session_profile("GLM-5.3-Flash", "zai-coding"),
        capabilities={"filesystem": True, "network": True},
    ),
    HarnessDefinition(
        id="mimo+mimo-x-pro-preview",
        display_name="MiMo Desktop + MiMo-X-Pro-Preview",
        binary=MIMO_ADAPTER_BINARY,
        evaluation=None,
        authoring=_mimo_session_profile("mimo-x-pro-preview"),
        capabilities={"filesystem": True, "network": True},
    ),
    HarnessDefinition(
        id="mimo+mimo-x-flash-preview",
        display_name="MiMo Desktop + MiMo-X-Flash-Preview",
        binary=MIMO_ADAPTER_BINARY,
        evaluation=None,
        authoring=_mimo_session_profile("mimo-x-flash-preview"),
        capabilities={"filesystem": True, "network": True},
    ),
    HarnessDefinition(
        id="mimo+mimo-v2.6-pro",
        display_name="MiMo Desktop + MiMo-V2.6-Pro",
        binary=MIMO_ADAPTER_BINARY,
        evaluation=None,
        authoring=_mimo_session_profile("mimo-v2.6-pro"),
        capabilities={"filesystem": True, "network": True},
    ),
    _definition(
        "minimaxcli+minimax-m3.1-flash-preview",
        "MiniMax CLI + MiniMax-M3.1-Flash-Preview",
        "mcode",
        ("exec", "--permission", "full", "-m", "minimax/MiniMax-M3.1-Flash-Preview"),
        "argv_append",
        # mcode exposes ACP config options "model" and "thinkingEffort"; the
        # ":thinking" model variant keeps reasoning forced on and thought_level
        # "max" is the required benchmark effort (same policy as kimi).
        authoring=_acp_profile(
            ("acp",),
            "m:minimax:MiniMax-M3.1-Flash-Preview:v:thinking",
            policy="local-trusted-acp-mcode",
            thought_level="max",
        ),
    ),
    _definition(
        "minimaxcli+minimax-m4",
        "MiniMax CLI + MiniMax-M4",
        "mcode",
        ("exec", "--permission", "full", "-m", "minimax/MiniMax-M4"),
        "argv_append",
        # M4 keeps reasoning forced on in mcode's config, but the ACP model
        # catalog still splits ":v:" and ":v:thinking"; only the thinking value
        # exists alongside M3.1's, so name it explicitly rather than relying on
        # exec's separate (smaller) runtime catalog.
        authoring=_acp_profile(
            ("acp",),
            "m:minimax:MiniMax-M4:v:thinking",
            policy="local-trusted-acp-mcode",
            thought_level="max",
        ),
    ),
    _definition(
        "minimaxcli+minimax-m4-apikey",
        "MiniMax CLI + MiniMax-M4 (API key)",
        "mcode",
        ("exec", "--permission", "full", "-m", "minimax/MiniMax-M4"),
        "argv_append",
        # Same model as the definition above, different credential source. mcode
        # resolves its whole data directory (config, credentials, sessions) from
        # MINIMAX_DATA_DIR, so pointing one import at a second directory lets an
        # API key run alongside the managed OAuth login instead of replacing it.
        # The variable has to be allowlisted or the child never sees it and both
        # imports would bill the same credential.
        authoring=_acp_profile(
            ("acp",),
            "m:minimax:MiniMax-M4:v:thinking",
            policy="local-trusted-acp-mcode",
            thought_level="max",
            environment_allowlist=(*ACP_TRUSTED_ENV, "MINIMAX_DATA_DIR"),
        ),
    ),
    HarnessDefinition(
        id="agy+gemini-4-neon",
        display_name="Antigravity CLI + Gemini 4 Neon (XHigh)",
        binary="agy",
        evaluation=None,
        authoring=replace(
            _acp_profile(
                ("acp", "--dangerously-skip-permissions"),
                "gemini-4-neon",
                policy="local-trusted-acp-agy",
                environment_allowlist=AGY_TRUSTED_ENV,
                thought_level="xhigh",
            ),
            selected_model_id="gemini-4-neon",
            selected_model_provider="google-antigravity",
        ),
        capabilities={"filesystem": True, "network": True},
    ),
    _definition(
        "minimaxcli+minimax-m4-session",
        "MiniMax CLI + MiniMax-M4 (exec json, same session)",
        str(Path(__file__).resolve().parent / "scripts" / "mcode_session_wrapper.py"),
        ("exec", "--permission", "full", "--output-format", "json",
         "--model", "custom_provider:minimax-m4/MiniMax-M4"),
        "argv_append",
        authoring=replace(
            _profile(
                ("exec", "--permission", "full", "--output-format", "json",
                 "--model", "custom_provider:minimax-m4/MiniMax-M4"),
                "argv_append",
                policy="local-trusted-mcode",
            ),
            environment_allowlist=(*LOCAL_TRUSTED_ENV, "MINIMAX_DATA_DIR", "MINIMAX_M4_API_KEY", "MCODE_BIN", "MCODE_DATA_TEMPLATE"),
        ),
    ),
    _definition(
        "minimaxcli+minimax-m4-cn",
        "MiniMax CLI (CN build) + MiniMax-M4 over ACP, max thinking effort",
        "mcode",
        ("exec", "--permission", "full", "-m", "minimax/MiniMax-M4"),
        "argv_append",
        # The CN build's ACP catalog names the model "minimax/MiniMax-M4" and exposes
        # thinkingEffort as a session option with a "max" value; the older catalog key
        # "m:minimax:MiniMax-M4:v:thinking" is rejected with acp_model_unavailable.
        authoring=_acp_profile(
            ("acp",),
            "minimax/MiniMax-M4",
            policy="local-trusted-acp-mcode",
            thought_level="max",
            environment_allowlist=(*ACP_TRUSTED_ENV, "MINIMAX_DATA_DIR"),
        ),
    ),
    _definition(
        "minimaxcli+minimax-m4-acp-pool",
        "MiniMax CLI + MiniMax-M4 (custom provider, ACP)",
        "mcode",
        ("exec", "--permission", "full", "-m", "custom_provider:minimax-m4/MiniMax-M4"),
        "argv_append",
        authoring=_acp_profile(
            ("acp",),
            "custom_provider:minimax-m4/MiniMax-M4",
            policy="local-trusted-acp-mcode",
            environment_allowlist=(*ACP_TRUSTED_ENV, "MINIMAX_DATA_DIR"),
        ),
    ),
)


def get_harness_definition(harness_id: str) -> HarnessDefinition | None:
    return next((item for item in HARNESS_DEFINITIONS if item.id == harness_id), None)


HARNESS_PRESETS: dict[str, dict] = {
    item.id: {
        "display_name": item.display_name,
        "binary": item.binary,
        "args_template": list(item.evaluation.argv),
        "stdin_prompt": item.evaluation.prompt_transport in {"stdin", "argv_after_flag"},
        **({"cwd_arg": item.evaluation.cwd_flag} if item.evaluation.cwd_flag else {}),
    }
    for item in HARNESS_DEFINITIONS
    if item.evaluation is not None
}


def get_harness_spec(harness_id: str) -> HarnessSpec | None:
    raw = HARNESS_PRESETS.get(harness_id)
    if raw is None:
        return None
    return HarnessSpec(
        id=harness_id,
        display_name=raw["display_name"],
        binary=raw["binary"],
        args_template=tuple(raw["args_template"]),
        stdin_prompt=bool(raw["stdin_prompt"]),
        cwd_arg=raw.get("cwd_arg"),
    )


# Per-invocation generation controls supported by each CLI integration.  These
# are deliberately capability-gated: passing an unknown flag to an agent CLI
# can either fail the run or, worse, be silently ignored and make two variants
# look comparable when they were actually identical.
GENERATION_PARAMETER_SPECS: dict[str, dict[str, dict[str, float | int]]] = {
    "qwen": {
        "max_tokens": {"min": 1, "max": 1_000_000, "step": 1024},
        "temperature": {"min": 0.0, "max": 2.0, "step": 0.1},
    },
    "opencode": {
        "max_tokens": {"min": 1, "max": 1_000_000, "step": 1024},
        "temperature": {"min": 0.0, "max": 2.0, "step": 0.1},
    },
    "kimi": {
        "max_tokens": {"min": 1, "max": 1_000_000, "step": 1024},
        "temperature": {"min": 0.0, "max": 2.0, "step": 0.1},
    },
}


AUTHORING_ADAPTER_SPECS: tuple[AuthoringAdapterSpec, ...] = tuple(
    AuthoringAdapterSpec(
        id=item.id,
        display_name=item.display_name,
        kind=item.authoring.kind,
        binary=item.authoring_binary or item.binary,
        argv=item.authoring.argv,
        prompt_transport=item.authoring.prompt_transport,
        cwd_binding=item.authoring.cwd_binding,
        environment_policy_id=item.authoring.environment_policy_id,
        environment_allowlist=item.authoring.environment_allowlist,
        version_probe_argv=item.authoring.version_probe_argv,
        generation_parameters=(
            {"temperature": {"min": 0.0, "max": 1.0, "step": 0.1}}
            if item.id == "builtin-python"
            else GENERATION_PARAMETER_SPECS.get(item.binary, {}) if item.evaluation is not None
            else {}
        ),
        capabilities=item.capabilities,
        prompt_flag=item.authoring.prompt_flag,
        cwd_flag=item.authoring.cwd_flag,
        execution_mode=item.authoring.execution_mode,
        acp_model_id=item.authoring.acp_model_id,
        acp_mode_id=item.authoring.acp_mode_id,
        acp_thought_level=item.authoring.acp_thought_level,
        session_id_flag=item.authoring.session_id_flag,
        selected_model_id=item.authoring.selected_model_id,
        selected_model_provider=item.authoring.selected_model_provider,
    )
    for item in HARNESS_DEFINITIONS
    if item.authoring is not None
)


def load_authoring_adapter_specs(path: Path | None) -> tuple[AuthoringAdapterSpec, ...]:
    """Load operator-owned trusted-local adapters from a strict JSON vector schema."""
    if path is None:
        return ()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot load authoring adapter config: {error}") from error
    if not isinstance(payload, list):
        raise ValueError("authoring adapter config must contain a JSON array")
    allowed = {
        "id", "display_name", "binary", "argv", "prompt_transport", "prompt_flag",
        "cwd_binding", "cwd_flag", "environment_policy_id", "environment_allowlist",
        "version_probe_argv", "generation_parameters", "capabilities",
        "execution_mode", "acp_model_id", "acp_mode_id", "session_id_flag",
    }
    required = {
        "id", "display_name", "binary", "argv", "prompt_transport",
        "environment_policy_id", "environment_allowlist", "version_probe_argv",
    }
    specs = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict) or set(item) - allowed or required - set(item):
            raise ValueError(f"invalid authoring adapter config entry at index {index}")
        vector_fields = ("argv", "environment_allowlist", "version_probe_argv")
        if any(
            not isinstance(item[field], list)
            or not all(isinstance(value, str) and value for value in item[field])
            for field in vector_fields
        ):
            raise ValueError(f"adapter vectors must contain non-empty strings at index {index}")
        if (
            item["prompt_transport"] not in {"stdin", "argv_append", "argv_after_flag"}
            or item.get("cwd_binding", "workspace") not in {"workspace", "argument"}
            or not item["version_probe_argv"]
            or any(not isinstance(item[field], str) or not item[field] for field in ("id", "display_name", "binary", "environment_policy_id"))
        ):
            raise ValueError(f"invalid authoring adapter metadata at index {index}")
        prompt_flag = item.get("prompt_flag")
        cwd_flag = item.get("cwd_flag")
        if (
            (item["prompt_transport"] == "argv_after_flag") != bool(prompt_flag)
            or (item.get("cwd_binding", "workspace") == "argument") != bool(cwd_flag)
        ):
            raise ValueError(f"adapter transport flags do not match their strategies at index {index}")
        generation = item.get("generation_parameters", {})
        capabilities = item.get("capabilities", {"filesystem": True, "network": True})
        execution_mode = item.get("execution_mode", "local_process")
        acp_model_id = item.get("acp_model_id")
        acp_mode_id = item.get("acp_mode_id")
        session_id_flag = item.get("session_id_flag")
        if not isinstance(generation, dict) or not isinstance(capabilities, dict):
            raise ValueError(f"adapter maps are invalid at index {index}")
        if execution_mode not in {"local_process", "acp_process", "native_cli_session"}:
            raise ValueError(f"invalid adapter execution mode at index {index}")
        if any(value is not None and (not isinstance(value, str) or not value) for value in (acp_model_id, acp_mode_id, session_id_flag)):
            raise ValueError(f"invalid session adapter metadata at index {index}")
        if execution_mode != "acp_process" and (acp_model_id is not None or acp_mode_id is not None):
            raise ValueError(f"ACP options require acp_process at index {index}")
        if (execution_mode == "native_cli_session") != (session_id_flag is not None):
            raise ValueError(f"session_id_flag requires native_cli_session at index {index}")
        if any(not isinstance(name, str) or not isinstance(value, bool) for name, value in capabilities.items()):
            raise ValueError(f"adapter capabilities must map strings to booleans at index {index}")
        if generation:
            raise ValueError(f"external adapter generation parameters need a built-in materializer at index {index}")
        specs.append(AuthoringAdapterSpec(
            id=item["id"],
            display_name=item["display_name"],
            kind="local_trusted",
            binary=item["binary"],
            argv=tuple(item["argv"]),
            prompt_transport=item["prompt_transport"],
            prompt_flag=prompt_flag,
            cwd_binding=item.get("cwd_binding", "workspace"),
            cwd_flag=cwd_flag,
            environment_policy_id=item["environment_policy_id"],
            environment_allowlist=tuple(item["environment_allowlist"]),
            version_probe_argv=tuple(item["version_probe_argv"]),
            generation_parameters=generation,
            capabilities=capabilities,
            execution_mode=execution_mode,
            acp_model_id=acp_model_id,
            acp_mode_id=acp_mode_id,
            session_id_flag=session_id_flag,
        ))
    return tuple(specs)


def generation_parameter_specs(harness_id: str) -> dict[str, dict[str, float | int]]:
    harness = get_harness_spec(harness_id)
    if harness is None:
        return {}
    return GENERATION_PARAMETER_SPECS.get(harness.binary, {})


def validate_generation_parameters(
    harness_id: str,
    *,
    max_tokens: int | None,
    temperature: float | None,
) -> str | None:
    specs = generation_parameter_specs(harness_id)
    supplied = {"max_tokens": max_tokens, "temperature": temperature}
    for name, value in supplied.items():
        if value is None:
            continue
        spec = specs.get(name)
        if not spec:
            return f"Harness '{harness_id}' does not support {name}"
        if value < spec["min"] or value > spec["max"]:
            return f"{name} must be between {spec['min']} and {spec['max']}"
    return None


class Settings(BaseSettings):
    sandbox_dir: Path = Path("./sandbox")
    data_dir: Path = Path("./data")
    authoring_results_dir: Path = Path("./OUTPUT_DATA")
    # Seconds an authoring harness may remain without assistant-output activity.
    authoring_attempt_wall_timeout_file: Path | None = None
    authoring_attempt_wall_timeout_seconds: int = Field(default=14400, ge=1, le=86400)
    # Automatic continuation attempts after a transient harness interruption.
    # -1 means "keep retrying until the round succeeds or the run is cancelled".
    # A bounded budget turns one flaky session into a failed round that has to
    # be re-run by hand; these errors are transient by nature (a dropped ACP
    # request, a provider that was briefly at capacity), so the round is worth
    # more than the retry counter. Set a finite value to opt back into the
    # bounded behaviour.
    authoring_attempt_retry_count: int = Field(default=-1, ge=-1, le=10)
    kimi_quota_retry_seconds: int = Field(default=60, ge=5, le=3600)
    kimi_quota_max_retries: int = Field(default=240, ge=1, le=10000)
    # Avoid a burst of simultaneous model requests when a batch starts or a
    # completed target frees a slot; the gate also applies to replacement
    # targets and leaves already-running lanes untouched.
    authoring_batch_start_stagger_seconds: float = Field(default=10.0, ge=0.0, le=300.0)
    # Arena-owned ``dsh web`` service: persistent authoring conversations live there.
    dsh_web_port: int = Field(default=3082, ge=1024, le=65535)
    dsh_web_home: Path = Path("./data/dsh-web-home")
    # Bytes retained from authoring harness output; the UI contract caps this at 24 KiB.
    authoring_log_max_bytes: int = Field(default=24576, ge=1024, le=24576)
    # Aggregate regular-file bytes eligible for one published authoring checkpoint.
    authoring_checkpoint_max_bytes: int = Field(default=536870912, ge=1048576, le=4294967296)
    authoring_export_max_files: int = Field(default=100000, ge=1, le=200000)
    authoring_export_max_bytes: int = Field(default=8589934592, ge=1048576, le=34359738368)
    authoring_export_build_timeout_seconds: int = Field(default=300, ge=10, le=3600)
    # Optional server-owned JSON registry for additional trusted-local command profiles.
    authoring_adapter_config: Path | None = None
    # ZCode app-server cannot expose the CLI-only ``--browser-use=headless``
    # backend, so ZCode checkpoints are rendered by the arena before publish.
    zcode_browser_validation: bool = True
    zcode_browser_executable: Path | None = None
    zcode_browser_timeout_seconds: int = Field(default=30, ge=5, le=300)
    # A single agent shell command must not hold a ZCode turn forever.  This is
    # enforced by the arena from ``tool.updated`` events; the upstream CLI is
    # intentionally left untouched.
    zcode_tool_timeout_seconds: int = Field(default=900, ge=30, le=3600)
    # Keep room for legitimate long authoring turns while bounding a broken
    # tool/debug loop.  Inactivity timeout remains the first line of defense.
    # The official ZCode client can legitimately finish a large max-tier turn
    # well after two hours when native SSE retries accumulate. Leave four hours
    # of headroom so Arena does not discard a turn that is still completing
    # normally (a live turn completed at roughly 2h35 after repeated 429s).
    zcode_turn_hard_cap_seconds: int = Field(default=14400, ge=300, le=86400)
    # Bound the complete Arena attempt, including at most one continuation,
    # so a late native completion cannot keep a lane occupied indefinitely.
    zcode_attempt_hard_cap_seconds: int = Field(default=14400, ge=300, le=86400)
    # A continuation gets a shorter independent watchdog because it resumes
    # an already-running persisted conversation rather than starting fresh.
    zcode_continuation_hard_cap_seconds: int = Field(default=14400, ge=60, le=14400)
    zcode_continuation_inactivity_seconds: int = Field(default=900, ge=60, le=3600)
    # MCP registration is normally finished within seconds.  If no model or
    # real tool event follows it, recycle only that attempt instead of holding
    # a batch worker for the full one-hour inactivity timeout.  Model retry
    # notifications count as a startup signal, so a genuine 429 retry storm
    # is not cut off by this guard.
    zcode_startup_inactivity_seconds: int = Field(default=180, ge=30, le=1800)
    # Give app-server a short window to emit a late turn.completed/turn.failed
    # after cancellation before closing the persisted session.
    zcode_cancel_grace_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    # ZCode's exhausted-turn continuation follows the same bounded backoff
    # shape as dsh's retry plugin, while keeping the lane in its existing
    # session/workspace.  Defaults avoid multi-minute 429 stalls.
    zcode_retry_initial_delay_seconds: float = Field(default=5.0, ge=0.1, le=60.0)
    zcode_retry_max_delay_seconds: float = Field(default=5.0, ge=0.1, le=300.0)
    # MiMo Desktop is reached over HTTP and owns its own conversation
    # history, so its bounds mirror the ZCode ones.  There is deliberately
    # no tool-level watchdog: MiMo's SSE frames carry no per-tool-call
    # lifecycle, so turn-level inactivity is the finest available grain.
    mimo_turn_hard_cap_seconds: int = Field(default=14400, ge=300, le=86400)
    mimo_attempt_hard_cap_seconds: int = Field(default=14400, ge=300, le=86400)
    mimo_continuation_hard_cap_seconds: int = Field(default=14400, ge=60, le=14400)
    mimo_continuation_inactivity_seconds: int = Field(default=900, ge=60, le=3600)
    mimo_retry_initial_delay_seconds: float = Field(default=5.0, ge=0.1, le=60.0)
    mimo_retry_max_delay_seconds: float = Field(default=5.0, ge=0.1, le=300.0)
    # Checkpoint rendering shares ZCode's browser configuration; this flag
    # only lets MiMo be turned off independently.
    mimo_browser_validation: bool = True
    # Advisory floor used by diagnostics: lanes claim from a pool the
    # operator pre-built, so a run cannot exceed it.
    mimo_pool_minimum: int = Field(default=1, ge=1, le=64)
    playwright_headless: bool = True
    playwright_viewport_width: int = 1280
    playwright_viewport_height: int = 720
    # Headless Chromium defaults to SwiftShader (software WebGL). Measured on this host: a
    # 300-cube scene runs at 18 FPS software vs 120 FPS on the real GPU, and a scene with one
    # Draco GLB drops to 0.5 FPS — slow enough that Playwright input dispatch takes seconds and
    # a working app looks frozen. Every FPS figure and every input timing is then a property of
    # the harness, not the generated code, so the browser must be given a hardware GL path.
    playwright_gpu: bool = True
    server_port: int = 8400
    preview_host: str = "127.0.0.1"
    preview_port: int = 8401
    preview_origin: str | None = None
    control_origin: str | None = None
    preview_server_enabled: bool = True

    model_config = {"env_prefix": "ARENA_"}


def resolve_control_origin() -> str:
    """The one origin allowed to frame preview content, and nothing more.

    Generated content is still never served from this origin: it names the control application
    so that application's sandboxed iframe can frame a published checkpoint. `preview_host` is
    reused because it is the single loopback-host knob both servers are already reached on
    (`authoring_execution.get_execution_projection` composes the preview origin the same way),
    and `server_port` is the existing control port, so the default tracks `ARENA_SERVER_PORT`
    without introducing a second host setting.
    """
    return settings.control_origin or f"http://{settings.preview_host}:{settings.server_port}"


def browser_launch_args() -> list[str]:
    """Chromium flags for unattended storage and headless WebGL.

    ANGLE's backend has to be named per platform; asking for Metal on Linux makes Chromium fall
    back to software silently, which is the failure this is meant to prevent. Whatever happens,
    `_collect_evidence` records the renderer string it actually got in `host_gl`, so a run is
    never scored on an unverified assumption about the GL path.
    """
    platform_args = (
        ["--password-store=basic", "--use-mock-keychain"]
        if sys.platform == "darwin"
        else []
    )
    if not settings.playwright_gpu:
        return platform_args
    common = ["--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"]
    if sys.platform == "darwin":
        return [*platform_args, "--use-gl=angle", "--use-angle=metal", *common]
    if sys.platform.startswith("linux"):
        return ["--use-gl=angle", "--use-angle=gl", "--enable-features=Vulkan", *common]
    return common


settings = Settings()
