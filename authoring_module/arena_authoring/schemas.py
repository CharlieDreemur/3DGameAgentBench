from datetime import datetime
from math import isfinite
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

class DraftDocumentPayload(BaseModel):
    title: str = ""
    rounds: list["DraftRoundPayload"] = Field(default_factory=list)


class DraftRoundPayload(BaseModel):
    id: str | None = None
    turn_type: str = "build"
    prompt: str = ""

class DraftSnapshotPayload(DraftDocumentPayload):
    base_revision: int


class AuthoringImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_revision: int = Field(ge=1)
    adapter_id: str = Field(min_length=1, max_length=200)
    source_text: str = Field(min_length=1, max_length=500_000)


class AuthoringImportRound(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_type: Literal["build", "add", "modify", "remove"]
    prompt: str = Field(min_length=1, max_length=200_000)


class AuthoringImportDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=500)
    rounds: list[AuthoringImportRound] = Field(min_length=1, max_length=12)


class AuthoringImportResponse(AuthoringImportDocument):
    adapter_id: str
    adapter_version: str


class AuthoringBatchScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_path: str = Field(min_length=1, max_length=4096)


class AuthoringFolderPickerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_path: str | None = Field(default=None, max_length=4096)


class AuthoringFolderPickerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str | None


class AuthoringBatchScanGameResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    game_key: str
    source_fingerprint: str
    round_count: int
    prompt_files: list[str]
    context_files: list[str]
    payload_file_count: int
    payload_bytes: int
    warnings: list[str] = Field(default_factory=list)
    source_id: str | None = None
    draft_id: str | None = None


class AuthoringBatchScanResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_path: str
    collection_key: str
    game_count: int
    round_count: int
    games: list[AuthoringBatchScanGameResponse]


class AuthoringBatchStartRequest(AuthoringBatchScanRequest):
    parser_adapter_id: str = Field(min_length=1, max_length=200)
    target_adapter_ids: list[str] = Field(min_length=1, max_length=10)
    game_keys: list[str] = Field(default_factory=list, max_length=200)
    concurrency: int = Field(default=8, ge=1)
    through_round: int | None = Field(default=None, ge=1)


class AuthoringDraftBatchStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_revision: int = Field(ge=1)
    target_adapter_ids: list[str] = Field(min_length=1, max_length=10)
    concurrency: int | None = Field(default=None, ge=1)
    through_round: int | None = Field(default=None, ge=1)


class AuthoringBatchTargetResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    game_key: str
    source_fingerprint: str
    adapter_id: str
    status: str
    draft_id: str | None = None
    lane_set_id: str | None = None
    lane_id: str | None = None
    current_round: int
    total_rounds: int
    error_code: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class AuthoringBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source_root: str
    parser_adapter_id: str
    target_adapter_ids: list[str]
    concurrency: int
    status: str
    cancel_requested: bool
    error_code: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    targets: list[AuthoringBatchTargetResponse]
    terminal_log: list[str] = Field(default_factory=list)
    recovery_steps: list[str] = Field(default_factory=list)


class DraftRevisionPayload(BaseModel):
    base_revision: int


class DuplicateDraftRequest(DraftRevisionPayload):
    pass


class DraftIssueResponse(BaseModel):
    code: str
    severity: str = "error"
    message: str
    location: str
    field: str
    round_id: str | None = None
    round_position: int | None = None
    locations: list[dict] = Field(default_factory=list)


class DraftSummaryResponse(BaseModel):
    id: str
    title: str
    revision: int
    validation_status: str
    round_count: int
    created_at: datetime
    updated_at: datetime


class DraftHistoryEventResponse(BaseModel):
    id: str
    revision: int
    action: str
    detail_json: dict
    created_at: datetime


class DraftHistoryPageResponse(BaseModel):
    items: list[DraftHistoryEventResponse]
    has_more: bool


class DraftSnapshotResponse(DraftSummaryResponse):
    rounds: list[DraftRoundPayload]
    issues: list[DraftIssueResponse]


class AuthoringAdapterSetupGuideResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    harness_label: str
    install_commands: list[str] = Field(default_factory=list)
    configuration_steps: list[str] = Field(default_factory=list)
    verification_commands: list[str] = Field(default_factory=list)
    docs_url: str | None = None
    notes: list[str] = Field(default_factory=list)


class AuthoringAdapterStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    kind: str
    checked: bool = True
    available: bool
    eligible: bool = False
    execution_eligible: bool = False
    unavailable_reason_code: str | None = None
    reason: str | None = None
    version: str | None = None
    capabilities: dict[str, bool] = Field(default_factory=dict)
    setup: AuthoringAdapterSetupGuideResponse


class AuthoringAdapterDiscoveryResponse(BaseModel):
    registry_status: Literal["available", "empty", "unavailable"]
    adapters: list[AuthoringAdapterStatusResponse]


class AuthoringLaneSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter_id: str
    generation_parameters: dict[str, float | int] = Field(default_factory=dict)

    @field_validator("generation_parameters", mode="before")
    @classmethod
    def generation_parameters_are_finite_numbers(cls, values: object) -> object:
        if not isinstance(values, dict) or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value)
            for value in values.values()
        ):
            raise ValueError("generation parameters must be finite numbers")
        return values


class AuthoringLaneSetupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_revision: int
    selections: list[AuthoringLaneSelection] = Field(min_length=1, max_length=10)


class AuthoringHarnessBuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_revision: int
    selection: AuthoringLaneSelection


class AuthoringLaneAdapterResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    kind: str
    version: str
    capabilities: dict[str, bool] = Field(default_factory=dict)
    execution_eligible: bool = False
    unavailable_reason_code: str | None = None
    unavailable_reason: str | None = None


class AuthoringLaneResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    ordinal: int
    label: str
    adapter: AuthoringLaneAdapterResponse
    namespaces: dict[str, str]
    created_at: datetime


class AuthoringLaneSetResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    draft_id: str
    draft_revision: int
    frozen_snapshot: dict
    initialization_state: str
    expected_lane_count: int
    lanes: list[AuthoringLaneResponse]
    created_at: datetime


class AuthoringStartAttemptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_draft_revision: int = Field(ge=1)
    expected_state_generation: int = Field(ge=0)


class AuthoringAttemptCommandRequest(AuthoringStartAttemptRequest):
    pass


class AuthoringResumeLaneRequest(AuthoringStartAttemptRequest):
    pass


class AuthoringRebuildRoundRequest(AuthoringStartAttemptRequest):
    predecessor_checkpoint_id: str | None = None


class AuthoringExecutionReadQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuthoringBoundedLogResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    line_count: int
    byte_count: int
    truncated: bool


class AuthoringCheckpointResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    attempt_id: str
    round_position: int
    prompt_sha256: str
    manifest_sha256: str
    artifact_sha256: str
    entry_path: str
    file_count: int
    publish_state: str
    published_at: datetime
    preview_url: str | None = None


class AuthoringRoundAttemptResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    round_position: int
    attempt_ordinal: int
    status: str
    prompt_sha256: str
    exit_code: int | None = None
    terminal_reason: str | None = None
    bounded_log: AuthoringBoundedLogResponse
    log_tail: list[str] = Field(default_factory=list)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class AuthoringAttemptEventResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sequence: int
    event_type: str
    reason_code: str | None = None
    state_generation: int
    occurred_at: datetime


class AuthoringLaneExecutionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lane_id: str
    status: str
    next_round_position: int
    state_generation: int
    active_attempt_id: str | None = None
    attempts: list[AuthoringRoundAttemptResponse]
    checkpoints: list[AuthoringCheckpointResponse]
    available_actions: list[str]
    blocking_reason: dict | None = None
    preview_url: str | None = None


class AuthoringExecutionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lane_set_id: str
    draft_id: str
    draft_revision: int
    lanes: list[AuthoringLaneExecutionResponse]


class AuthoringWorkspaceOpenResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    opened: bool


class PluginManifestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    version: str
    kind: Literal["sidecar-webapp"]
    protocol_version: int
    capabilities: list[str]
    serve_module: str
    data_dir_name: str
    sandbox_dir_name: str
    manifest_path: str
    health_path: str


class AuthoringTaskPackageExportResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package_id: str
    draft_id: str
    folder_path: str
    zip_name: str
    zip_size_bytes: int
    build_count: int
    checkpoint_count: int
    manifest_sha256: str
    file_count: int
    total_bytes: int


class AuthoringTaskPackageFolderImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder_path: str = Field(min_length=1, max_length=4096)


class AuthoringTaskPackageImportResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package_id: str
    draft_id: str
    title: str
    build_count: int
    checkpoint_count: int
