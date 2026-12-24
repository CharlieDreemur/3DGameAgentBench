const API = window.ARENA_AUTHORING_API_BASE || '.';
const TURN_TYPE_LABELS = {
    build: '构建 build',
    add: '新增 add',
    modify: '修改 modify',
    remove: '撤除 remove',
};
const MAX_HARNESS_BUILDS_PER_LANE_SET = 10;
let previewOrigin = `${window.location.protocol}//${window.location.hostname}:8401`;
let draftState = {
    drafts: [], active: null, dirty: false, saving: false, editGeneration: 0,
    openSequence: 0, historySequence: 0, listSequence: 0, longHorizonMode: null, authoringStage: 'tasks',
    blockedDeleteId: null, workspaceGeneration: 0,
    laneMode: false, laneSequence: 0, laneTargetId: null, laneTargetRevision: null, laneAdapters: [], laneSelection: [],
    laneSet: null, laneBinding: null, laneExecution: null, laneHistory: [], laneHistoryReadError: false, laneEventGeneration: 0, laneStatus: '', lanePending: false, lanePendingById: {}, laneConversationAttemptById: {}, laneBuildExpandedById: {}, laneReadError: false, laneNeedsRefresh: false, lanePollTimer: null, laneNewBuildOpen: false, laneNewBuildAdapterId: '', laneAdapterProbeSequence: 0, laneAdapterCheckingId: '',
    laneBatch: null, laneBatchAdapterIds: [], laneBatchModelByHarness: {}, laneBatchPickerAdapterId: '', laneBatchThroughRound: null, laneBatchPending: false, laneBatchError: '', laneBatchPollTimer: null,
    taskPackage: null,
    validationExpanded: false, laneOpenRound: 1, listExpanded: false,
    openRoundActions: null,
    importExpanded: false, importAdapters: [], importAdapterId: '', importText: '',
    importPending: false, importLoadingAdapters: false, importStatus: '', importAutosaveStatus: '', importSequence: 0, importAdapterSequence: 0,
};
let taskPackageImportState = {pending: false, folderPath: '', status: '', error: ''};
let draftClientRoundSequence = 0;

function draftRoundIdentity(round) {
    if (!round.id && !round.client_id) round.client_id = `client-round-${++draftClientRoundSequence}`;
    return round.id || round.client_id;
}

function resetDraftImportState() {
    draftState.importSequence += 1;
    draftState.importAdapterSequence += 1;
    draftState.importExpanded = false;
    draftState.importAdapters = [];
    draftState.importAdapterId = '';
    draftState.importText = '';
    draftState.importPending = false;
    draftState.importLoadingAdapters = false;
    draftState.importStatus = '';
    draftState.importAutosaveStatus = '';
}

function draftImportStorageKey(draft = draftState.active) {
    return draft?.id ? `arena-authoring-import-draft:v1:${draft.id}` : '';
}

function restoreDraftImportText(draft) {
    const key = draftImportStorageKey(draft);
    if (!key) return;
    try {
        const stored = JSON.parse(localStorage.getItem(key) || 'null');
        if (!stored || typeof stored.sourceText !== 'string' || !stored.sourceText) return;
        draftState.importText = stored.sourceText;
        draftState.importAutosaveStatus = '\u5df2\u6062\u590d\u6b64\u9898\u76ee\u5728\u672c\u6d4f\u89c8\u5668\u7684\u81ea\u52a8\u8349\u7a3f';
    } catch (_) {
        localStorage.removeItem(key);
    }
}

function autosaveDraftImportText() {
    const key = draftImportStorageKey();
    if (!key) return;
    try {
        if (draftState.importText) {
            localStorage.setItem(key, JSON.stringify({sourceText: draftState.importText, updatedAt: new Date().toISOString()}));
            draftState.importAutosaveStatus = '\u5df2\u81ea\u52a8\u4fdd\u5b58\u5230\u6b64\u6d4f\u89c8\u5668';
        } else {
            localStorage.removeItem(key);
            draftState.importAutosaveStatus = '\u81ea\u52a8\u8349\u7a3f\u5df2\u6e05\u7a7a';
        }
    } catch (_) {
        draftState.importAutosaveStatus = '\u65e0\u6cd5\u81ea\u52a8\u4fdd\u5b58\uff1b\u8bf7\u4fdd\u7559\u5f53\u524d\u9875\u9762\u5185\u5bb9';
    }
}

function replaceActiveDraft(draft) {
    if (draftState.laneMode && (
        draftState.laneTargetId !== draft?.id
        || (draftState.laneTargetRevision != null && draftState.laneTargetRevision !== draft?.revision)
    )) resetLaneMode();
    draftState.workspaceGeneration += 1;
    draftState.taskPackage = null;
    draftState.active = draft;
    draft?.rounds?.forEach(draftRoundIdentity);
    resetDraftImportState();
    restoreDraftImportText(draft);
}

function clearActiveDraft() {
    if (draftState.laneMode) resetLaneMode();
    draftState.workspaceGeneration += 1;
    draftState.taskPackage = null;
    draftState.active = null;
    resetDraftImportState();
}

function captureWorkspaceOperation() {
    return {
        generation: draftState.workspaceGeneration,
        activeId: draftState.active?.id || null,
        editGeneration: draftState.editGeneration,
    };
}

function workspaceOperationIsCurrent(operation, requireEditGeneration = false) {
    return operation.generation === draftState.workspaceGeneration
        && operation.activeId === (draftState.active?.id || null)
        && (!requireEditGeneration || operation.editGeneration === draftState.editGeneration);
}

async function loadRuntimeConfig() {
    try {
        const config = await (await fetch(`${API}/api/runtime-config`)).json();
        if (config.preview_origin) {
            previewOrigin = new URL(config.preview_origin).origin;
        } else if (config.preview_port) {
            previewOrigin = `${window.location.protocol}//${window.location.hostname}:${config.preview_port}`;
        }
    } catch (err) {
        console.warn('Using default preview origin:', err);
    }
}

function previewUrl(path) {
    return path ? new URL(path, `${previewOrigin}/`).href : '';
}

// --- Navigation ---
document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        showView(btn.dataset.view);
    });
});
function isAuthoringView(view) {
    return view === 'authoring';
}

function showView(view) {
    showViewNow(view);
}

function showViewNow(view) {
    if (!isAuthoringView(view)) return;
    document.querySelectorAll('.view').forEach(s => s.classList.add('hidden'));
    document.getElementById('authoring-section').classList.remove('hidden');
    setLongHorizonModeNow('drafts');
    const navButton = document.querySelector('.nav-btn[data-view="authoring"]');
    if (navButton) {
        document.querySelectorAll('.nav-btn').forEach(button => button.classList.toggle('active', button === navButton));
    }
}

function setLongHorizonModeNow(mode) {
    if (mode !== 'drafts') return;
    draftState.longHorizonMode = 'drafts';
    syncAuthoringStageShell();
    if (draftState.authoringStage === 'build') renderAuthoringBuildStage();
    else loadDrafts();
}

function authoringDraftReady(draft = draftState.active) {
    return Boolean(draft && !draftState.dirty && draft.validation_status === 'ready' && !blockingDraftIssues(draft).length);
}

const AUTHORING_STAGES = [
    ['tasks', 'authoring-task-tab', 'authoring-task-panel'],
    ['build', 'authoring-build-tab', 'authoring-build-panel'],
];

function normalizedAuthoringStage(stage) {
    return AUTHORING_STAGES.some(([name]) => name === stage) ? stage : 'tasks';
}

function syncAuthoringStageShell() {
    const stage = normalizedAuthoringStage(draftState.authoringStage);
    draftState.authoringStage = stage;
    const workspace = document.getElementById('draft-workspace');
    const descriptors = AUTHORING_STAGES.map(([name, tabId, panelId]) => [name, document.getElementById(tabId), document.getElementById(panelId)]);
    if (!workspace || descriptors.some(([, tab, panel]) => !tab || !panel)) return;
    descriptors.forEach(([name, tab, panel]) => {
        const active = name === stage;
        tab.classList.toggle('is-active', active);
        tab.setAttribute('aria-selected', active ? 'true' : 'false');
        tab.tabIndex = active ? 0 : -1;
        panel.classList.toggle('hidden', !active);
    });
    const panel = document.getElementById(stage === 'tasks' ? 'authoring-task-panel' : 'authoring-build-panel');
    if (panel) panel.appendChild(workspace);
}

function setAuthoringStage(stage) {
    const next = normalizedAuthoringStage(stage);
    if (next === 'build' && draftState.active && draftState.dirty) {
        guardDraftNavigation(() => setAuthoringStageNow(next), document.activeElement);
        return;
    }
    setAuthoringStageNow(next);
}

function setAuthoringStageNow(stage) {
    draftState.authoringStage = normalizedAuthoringStage(stage);
    syncAuthoringStageShell();
    if (draftState.authoringStage === 'build') renderAuthoringBuildStage();
    else {
        document.getElementById('authoring-build-empty')?.replaceChildren();
        renderDraftWorkspace();
        loadDrafts();
    }
}

function renderAuthoringBuildStage() {
    const empty = document.getElementById('authoring-build-empty');
    const workspace = document.getElementById('draft-workspace');
    if (!empty || !workspace) return;
    empty.replaceChildren();
    if (authoringDraftReady()) {
        empty.classList.add('hidden');
        workspace.classList.remove('hidden');
        if (draftState.laneMode && (
            draftState.laneTargetId !== draftState.active.id
            || (draftState.laneTargetRevision != null && draftState.laneTargetRevision !== draftState.active.revision)
        )) resetLaneMode();
        if (draftState.laneMode) renderLaneWorkspace();
        else enterLaneMode();
        return;
    }
    empty.classList.remove('hidden');
    workspace.classList.add('hidden');
    const card = document.createElement('section');
    card.className = 'authoring-build-gate';
    const state = document.createElement('span');
    state.className = 'authoring-build-gate-state';
    state.textContent = draftState.active ? 'NEEDS ATTENTION' : 'SELECT A TASK';
    const title = document.createElement('h3');
    title.textContent = draftState.active ? '先完成并保存轮次任务' : '先选择一个轮次任务';
    const body = document.createElement('p');
    body.textContent = draftState.active
        ? 'Codex 只会读取已保存且通过格式检查的轮次。返回后补齐每轮任务需求，再进入这里构建。'
        : '构建页会沿用你在第一步选中的草稿，并从第 1 轮开始生成 cp1。';
    const action = document.createElement('button');
    action.type = 'button';
    action.className = 'primary';
    action.textContent = draftState.active ? '返回轮次任务继续编辑' : '去选择轮次任务';
    action.addEventListener('click', () => setAuthoringStage('tasks'));
    card.append(state, title, body, action);
    empty.appendChild(card);
}

async function createDraft() {
    if (draftState.active && draftState.dirty) {
        guardDraftNavigation(() => createDraftNow(), document.activeElement);
        return;
    }
    return createDraftNow();
}

async function createDraftNow() {
    const operation = captureWorkspaceOperation();
    const response = await fetch(`${API}/api/drafts`, { method: 'POST' });
    if (!workspaceOperationIsCurrent(operation, true)) {
        await loadDrafts();
        return null;
    }
    if (!response.ok) throw new Error('无法新建任务草稿');
    const created = await response.json();
    if (!workspaceOperationIsCurrent(operation, true)) {
        await loadDrafts();
        return null;
    }
    replaceActiveDraft(created);
    draftState.dirty = false;
    draftState.editGeneration = 0;
    await loadDrafts();
    const applied = captureWorkspaceOperation();
    if (!workspaceOperationIsCurrent(applied, true)) return null;
    renderDraftWorkspace();
    scheduleDraftValidation();
    loadDraftHistory();
    return created;
}

async function openDraft(draftId) {
    if (draftState.active?.id !== draftId && draftState.dirty) {
        guardDraftNavigation(() => openDraftNow(draftId), document.activeElement);
        return;
    }
    return openDraftNow(draftId);
}

async function openDraftNow(draftId) {
    const sequence = draftState.openSequence + 1;
    draftState.openSequence = sequence;
    draftState.openTargetId = draftId;
    const workspace = document.getElementById('draft-workspace');
    workspace.textContent = '正在加载任务草稿…';
    workspace.classList.remove('hidden');
    const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draftId)}`);
    if (sequence !== draftState.openSequence || draftState.openTargetId !== draftId) return;
    if (!response.ok) {
        renderDraftOpenError();
        return;
    }
    const opened = await response.json();
    if (sequence !== draftState.openSequence || draftState.openTargetId !== draftId) return;
    replaceActiveDraft(opened);
    draftState.dirty = false;
    draftState.editGeneration = 0;
    draftState.selectedRoundId = opened.rounds[0]?.id || null;
    draftState.history = [];
    draftState.historyHasMore = false;
    draftState.historyError = false;
    renderDraftWorkspace();
    scheduleDraftValidation();
    loadDraftHistory();
}

function renderDraftOpenError() {
    clearActiveDraft();
    draftState.dirty = false;
    const workspace = document.getElementById('draft-workspace');
    workspace.className = 'draft-workspace draft-open-error';
    workspace.replaceChildren();
    const message = document.createElement('p');
    message.className = 'draft-error';
    message.setAttribute('aria-live', 'polite');
    message.textContent = '无法打开任务草稿。请返回任务列表后重试。';
    const back = document.createElement('button');
    back.type = 'button';
    back.textContent = '返回任务草稿';
    back.addEventListener('click', () => {
        workspace.replaceChildren();
        workspace.classList.add('hidden');
    });
    workspace.append(message, back);
}

async function saveDraft() {
    if (!draftState.active || draftState.saving) return false;
    await scheduleDraftValidation();
    draftState.saving = true;
    renderDraftWorkspace('保存中…');
    const snapshot = draftState.active;
    const sentGeneration = draftState.editGeneration;
    const sentBindings = draftSnapshotBindings(snapshot);
    const payload = draftSnapshotPayload(snapshot);
    const operation = captureWorkspaceOperation();
    let applied = operation;
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(snapshot.id)}/snapshot`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        if (!workspaceOperationIsCurrent(operation)) return false;
        if (!response.ok) throw new Error(response.status === 409 ? '保存冲突' : '保存失败');
        const saved = await response.json();
        if (!workspaceOperationIsCurrent(operation)) return false;
        if (draftState.editGeneration === sentGeneration) {
            replaceActiveDraft(saved);
            draftState.dirty = false;
        } else {
            rebaseDraftAfterSave(snapshot, sentBindings, saved);
            draftState.dirty = true;
            scheduleDraftValidation();
        }
        applied = captureWorkspaceOperation();
        await loadDrafts();
        if (!workspaceOperationIsCurrent(applied)) return false;
        draftState.saveMessage = draftState.dirty ? '已保存一个版本，后续修改尚未保存。' : '草稿已保存。';
        renderDraftWorkspace(draftState.saveMessage);
        loadDraftHistory();
        return !draftState.dirty;
    } catch (error) {
        if (!workspaceOperationIsCurrent(operation)) return false;
        renderDraftWorkspace(error.message === '保存冲突' ? '保存冲突：未保存的内容仍在此处。' : '保存失败：未保存的内容仍在此处。', true);
        return false;
    } finally {
        draftState.saving = false;
        if (draftState.active && workspaceOperationIsCurrent(applied)) renderDraftWorkspace();
    }
}



function activeRound() {
    const draft = draftState.active;
    if (!draft?.rounds.length) return null;
    const selected = draft.rounds.find(round => draftRoundIdentity(round) === draftState.selectedRoundId);
    return selected || draft.rounds[0];
}

function workspaceIdentityIsCurrent(operation) {
    return operation.generation === draftState.workspaceGeneration
        && operation.activeId === (draftState.active?.id || null);
}

function markDraftDirty(render = true) {
    draftState.dirty = true;
    draftState.editGeneration += 1;
    draftState.saveMessage = '';
    scheduleDraftValidation();
    if (render) renderDraftWorkspace();
}

function insertRound(index) {
    const draft = draftState.active;
    if (!draft || draftState.saving) return;
    const round = { id: null, client_id: null, turn_type: '', prompt: '' };
    draftRoundIdentity(round);
    draft.rounds.splice(index, 0, round);
    draftState.selectedRoundId = null;
    markDraftDirty();
}

function moveRound(roundId, direction) {
    const draft = draftState.active;
    if (draftState.saving) return;
    const index = draft?.rounds.findIndex(round => draftRoundIdentity(round) === roundId) ?? -1;
    const target = index + direction;
    if (index < 0 || target < 0 || target >= draft.rounds.length) return;
    [draft.rounds[index], draft.rounds[target]] = [draft.rounds[target], draft.rounds[index]];
    markDraftDirty();
}

function duplicateRound(roundId) {
    const draft = draftState.active;
    if (draftState.saving) return;
    const index = draft?.rounds.findIndex(round => draftRoundIdentity(round) === roundId) ?? -1;
    if (index < 0) return;
    const source = draft.rounds[index];
    const copy = {
        id: null,
        client_id: null,
        turn_type: source.turn_type,
        prompt: source.prompt,
    };
    draftRoundIdentity(copy);
    draft.rounds.splice(index + 1, 0, copy);
    draftState.selectedRoundId = null;
    markDraftDirty();
}

function deleteRound(roundId, trigger) {
    const draft = draftState.active;
    if (draftState.saving) return;
    const index = draft?.rounds.findIndex(round => draftRoundIdentity(round) === roundId) ?? -1;
    if (index < 0) return;
    openConfirmationDialog({
        title: `\u5220\u9664\u7b2c ${index + 1} \u8f6e\uff1f`,
        message: '该轮需求将被删除。此操作无法撤销。',
        target: { id: roundId || `new-${index}`, title: `\u7b2c ${index + 1} \u8f6e`, revision: draft.revision },
        trigger,
        confirmText: `\u5220\u9664\u7b2c ${index + 1} \u8f6e`,
        onConfirm: async () => {
            draft.rounds.splice(index, 1);
            draftState.selectedRoundId = draft.rounds[0]?.id || null;
            closeConfirmationDialog();
            markDraftDirty();
        },
    });
}

// Visual state only, applied in place. The collapse is a CSS clip rather than a <details>, `hidden` or
// `display: none` because Playwright's `get_by_role` engine resolves against the accessibility tree and
// skips content excluded from it: tests/test_task_authoring_browser.py queries two of the collapsed
// action buttons by role and reads `is_disabled()` on them, which needs them attached and in the tree.
// A clip leaves them rendered; a disclosure would resolve to zero elements and time out.
function applyRoundActionsState(item) {
    const open = Number(item.dataset.round) === draftState.openRoundActions;
    item.classList.toggle('actions-collapsed', !open);
    item.querySelector('.draft-round-actions-toggle')?.setAttribute('aria-expanded', open ? 'true' : 'false');
}

function renderRoundRail(draft) {
    const rail = document.createElement('aside');
    rail.className = 'draft-round-rail';
    const heading = document.createElement('h3');
    heading.textContent = '\u8f6e\u6b21';
    rail.appendChild(heading);
    if (!draft.rounds.length) {
        const add = document.createElement('button');
        add.type = 'button';
        add.textContent = '+ 添加第 1 轮';
        add.disabled = draftState.saving;
        add.addEventListener('click', () => insertRound(0));
        rail.appendChild(add);
    }
    draft.rounds.forEach((round, index) => {
        const item = document.createElement('section');
        item.className = 'draft-round-item';
        // Position, not round.id: a freshly inserted or duplicated round carries `id: null`, so ids
        // would collide across every unsaved round and reveal several action grids at once.
        item.dataset.round = String(index + 1);
        const selected = round === activeRound();
        if (selected) item.classList.add('selected');
        item.setAttribute('aria-current', selected ? 'true' : 'false');
        const select = document.createElement('button');
        select.type = 'button';
        select.className = 'draft-round-select';
        select.disabled = draftState.saving;
        select.textContent = `\u7b2c ${index + 1} \u8f6e \u00b7 ${TURN_TYPE_LABELS[round.turn_type] || '\u5f85\u9009\u62e9'}${selected ? ' \u00b7 \u5f53\u524d\u7f16\u8f91' : ''}`;
        select.addEventListener('click', () => { draftState.selectedRoundId = draftRoundIdentity(round); renderDraftWorkspace(); });
        const preview = document.createElement('p');
        preview.textContent = round.prompt || '\u672a\u7f16\u5199\u672c\u8f6e\u7528\u6237\u9700\u6c42';
        const actions = document.createElement('div');
        actions.className = 'draft-round-actions';
        actions.id = `draft-round-actions-${index + 1}`;
        const actionsToggle = document.createElement('button');
        actionsToggle.type = 'button';
        actionsToggle.className = 'draft-round-actions-toggle';
        actionsToggle.dataset.ui = 'round-actions-toggle';
        actionsToggle.textContent = '\u8f6e\u6b21\u64cd\u4f5c';
        actionsToggle.setAttribute('aria-controls', actions.id);
        actionsToggle.addEventListener('click', () => {
            const position = index + 1;
            draftState.openRoundActions = draftState.openRoundActions === position ? null : position;
            rail.querySelectorAll('.draft-round-item').forEach(entry => applyRoundActionsState(entry));
        });
        [['\u4e0a\u79fb', -1], ['\u4e0b\u79fb', 1]].forEach(([label, direction]) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.textContent = label;
            button.disabled = draftState.saving || (direction < 0 ? index === 0 : index === draft.rounds.length - 1);
            if (button.disabled) button.title = '\u5df2\u7ecf\u662f\u8fb9\u754c\u8f6e\u6b21';
            button.addEventListener('click', () => moveRound(draftRoundIdentity(round), direction));
            actions.appendChild(button);
        });
        const before = document.createElement('button');
        before.type = 'button'; before.textContent = '\u5728\u524d\u63d2\u5165'; before.disabled = draftState.saving; before.addEventListener('click', () => insertRound(index));
        const after = document.createElement('button');
        after.type = 'button'; after.textContent = '\u5728\u540e\u63d2\u5165'; after.disabled = draftState.saving; after.addEventListener('click', () => insertRound(index + 1));
        const copy = document.createElement('button');
        copy.type = 'button'; copy.textContent = '\u590d\u5236\u672c\u8f6e'; copy.disabled = draftState.saving; copy.addEventListener('click', () => duplicateRound(draftRoundIdentity(round)));
        const remove = document.createElement('button');
        remove.type = 'button'; remove.className = 'destructive'; remove.textContent = '\u5220\u9664\u672c\u8f6e'; remove.disabled = draftState.saving; remove.addEventListener('click', () => deleteRound(draftRoundIdentity(round), remove));
        actions.append(before, after, copy, remove);
        item.append(select, preview, actionsToggle, actions);
        applyRoundActionsState(item);
        rail.appendChild(item);
    });
    return rail;
}

function renderRoundEditor(round) {
    const editor = document.createElement('section');
    editor.className = 'draft-editor';
    const typeLabel = document.createElement('label'); typeLabel.textContent = '\u8f6e\u6b21\u7c7b\u578b';
    const type = document.createElement('select');
    type.dataset.draftField = 'turn_type';
    type.dataset.roundPosition = draftState.active.rounds.indexOf(round) + 1;
    [['', '\u8bf7\u9009\u62e9'], ['build', 'build'], ['add', 'add'], ['modify', 'modify'], ['remove', 'remove']].forEach(([value, label]) => {
        const option = document.createElement('option'); option.value = value; option.textContent = label; option.selected = value === round.turn_type; type.appendChild(option);
    });
    type.addEventListener('change', () => { round.turn_type = type.value; markDraftDirty(); });
    typeLabel.appendChild(type);
    const promptLabel = document.createElement('label'); promptLabel.textContent = '\u672c\u8f6e\u7528\u6237\u9700\u6c42';
    const prompt = document.createElement('textarea'); prompt.rows = 6; prompt.value = round.prompt;
    prompt.dataset.draftField = 'prompt';
    prompt.dataset.roundPosition = draftState.active.rounds.indexOf(round) + 1;
    prompt.addEventListener('input', () => { round.prompt = prompt.value; markDraftDirty(false); });
    promptLabel.appendChild(prompt);
    const helper = document.createElement('p'); helper.className = 'draft-helper'; helper.textContent = '\u53ea\u63cf\u8ff0\u672c\u8f6e\u8981\u505a\u7684\u4e8b\uff1b\u4e0d\u8981\u63d0\u524d\u900f\u9732\u540e\u7eed\u8f6e\u6b21\u3002';
    editor.append(typeLabel, promptLabel, helper);
    return editor;
}

function isWarningIssue(issue) {
    return issue.severity === 'warning';
}

function blockingDraftIssues(draft) {
    return (draft?.issues || []).filter(issue => !isWarningIssue(issue));
}

function renderValidation() {
    const panel = document.createElement('aside');
    panel.className = 'draft-validation';
    panel.id = 'draft-validation';
    panel.setAttribute('aria-live', 'polite');
    panel.setAttribute('aria-label', '草稿检查');
    const issues = draftState.active?.issues || [];
    const warnings = issues.filter(isWarningIssue);
    const errors = issues.filter(issue => !isWarningIssue(issue));
    const summary = document.createElement('p');
    summary.className = 'draft-validation-summary';
    summary.textContent = draftState.validationPending
        ? '正在检查草稿…'
        : draftState.validationError
            ? '暂时无法检查草稿。请保存当前内容后重试。'
            : errors.length
                ? `发现 ${errors.length} 个需要修复的问题；保存不会自动改写提示词。${warnings.length ? `另有 ${warnings.length} 条提醒不影响进入下一阶段。` : ''}`
                : warnings.length
                    ? `有 ${warnings.length} 条提醒仅供参考；当前草稿可进入下一阶段。`
                    : '当前草稿可进入下一阶段。';
    panel.appendChild(summary);
    if (draftState.validationError) {
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.textContent = '重新检查草稿';
        retry.addEventListener('click', scheduleDraftValidation);
        panel.appendChild(retry);
    }
    const list = document.createElement('ol');
    list.className = 'draft-validation-list';
    const groups = new Map();
    issues.forEach(issue => {
        const location = issue.location || '未标明位置';
        if (!groups.has(location)) groups.set(location, []);
        groups.get(location).push(issue);
    });
    groups.forEach((groupedIssues, location) => {
        const group = document.createElement('li');
        group.className = 'draft-validation-group';
        const title = document.createElement('strong');
        title.textContent = location;
        const entries = document.createElement('ol');
        groupedIssues.forEach(issue => {
            const item = document.createElement('li');
            item.dataset.severity = isWarningIssue(issue) ? 'warning' : 'error';
            const description = document.createElement('span');
            description.textContent = issue.message;
            const locate = document.createElement('button');
            locate.type = 'button';
            locate.textContent = '定位';
            locate.addEventListener('click', () => focusDraftIssue(issue));
            item.append(description, locate);
            entries.appendChild(item);
        });
        group.append(title, entries);
        list.appendChild(group);
    });
    const blocking = errors.length;
    // A disclosure over an empty list would be noise, so a clean draft keeps the list attached directly.
    if (!issues.length) {
        panel.appendChild(list);
        return panel;
    }
    // A <summary> is matched by neither `#draft-validation [aria-live]` nor `list.querySelectorAll('button')`,
    // which is why the reveal control is a disclosure rather than a button.
    const disclosure = document.createElement('details');
    disclosure.className = 'draft-validation-disclosure';
    const reveal = document.createElement('summary');
    reveal.textContent = `\u67e5\u770b\u660e\u7ec6\uff08${issues.length}\uff09`;
    disclosure.append(reveal, list);
    // Blocking issues force the panel open, so an unfixed draft can never feel ready; the remembered flag
    // stops a re-validation on every keystroke from re-collapsing a panel the author just opened.
    disclosure.open = blocking > 0 || draftState.validationExpanded;
    disclosure.addEventListener('toggle', () => { draftState.validationExpanded = disclosure.open; });
    panel.appendChild(disclosure);
    return panel;
}

function refreshValidationPanel() {
    const current = document.getElementById('draft-validation');
    if (current) current.replaceWith(renderValidation());
}

function renderDraftHistory() {
    const panel = document.createElement('details');
    panel.className = 'draft-history';
    panel.id = 'draft-history';
    const summary = document.createElement('summary');
    summary.textContent = '编辑历史';
    panel.appendChild(summary);
    const content = document.createElement('div');
    content.className = 'draft-history-content';
    if (draftState.historyLoading) {
        content.textContent = '正在加载编辑历史…';
    } else if (draftState.historyError) {
        const message = document.createElement('p');
        message.textContent = '无法加载编辑历史。草稿内容不受影响。';
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.textContent = '重新加载编辑历史';
        retry.addEventListener('click', loadDraftHistory);
        content.append(message, retry);
    } else if (!draftState.history?.length) {
        content.textContent = '还没有编辑记录';
    } else {
        const list = document.createElement('ol');
        draftState.history.forEach(event => {
            const item = document.createElement('li');
            item.tabIndex = 0;
            item.textContent = `${new Date(event.created_at).toLocaleString()} · ${event.action}`;
            list.appendChild(item);
        });
        content.appendChild(list);
        if (draftState.historyHasMore) {
            const partial = document.createElement('p');
            partial.textContent = '仅显示部分编辑记录';
            const more = document.createElement('button');
            more.type = 'button';
            more.textContent = '加载更多';
            more.addEventListener('click', () => loadDraftHistory(draftState.history.length));
            content.append(partial, more);
        }
    }
    panel.appendChild(content);
    return panel;
}

function renderDraftSidebar() {
    const side = document.createElement('aside');
    side.className = 'draft-side-panel';
    side.append(renderValidation(), renderDraftHistory());
    return side;
}

function refreshDraftHistory() {
    const current = document.getElementById('draft-history');
    if (current) {
        const replacement = renderDraftHistory();
        replacement.open = current.open;
        current.replaceWith(replacement);
    }
}

async function loadDraftHistory(offset = 0) {
    const draft = draftState.active;
    if (!draft) return;
    const sequence = draftState.historySequence + 1;
    const draftId = draft.id;
    draftState.historySequence = sequence;
    draftState.historyLoading = true;
    draftState.historyError = false;
    refreshDraftHistory();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/history?limit=20&offset=${offset}`);
        if (!response.ok) throw new Error('history unavailable');
        const page = await response.json();
        if (sequence !== draftState.historySequence || draftState.active?.id !== draftId) return;
        draftState.history = offset ? [...(draftState.history || []), ...page.items] : page.items;
        draftState.historyHasMore = page.has_more;
    } catch (error) {
        if (sequence !== draftState.historySequence || draftState.active?.id !== draftId) return;
        draftState.historyError = true;
    } finally {
        if (sequence === draftState.historySequence && draftState.active?.id === draftId) {
            draftState.historyLoading = false;
            refreshDraftHistory();
        }
    }
}

function focusDraftIssue(issue) {
    const draft = draftState.active;
    if (!draft || !issue.round_position) return;
    const round = draft.rounds[issue.round_position - 1];
    if (!round) return;
    draftState.selectedRoundId = round.id;
    renderDraftWorkspace();
    const controls = document.querySelectorAll('[data-draft-field]');
    const control = Array.from(controls).find(candidate => (
        candidate.dataset.draftField === issue.field
        && Number(candidate.dataset.roundPosition) === issue.round_position
    ));
    control?.focus();
}

function draftDocumentPayload(draft) {
    const snapshot = draftSnapshotPayload(draft);
    delete snapshot.base_revision;
    return snapshot;
}

async function scheduleDraftValidation() {
    const draft = draftState.active;
    if (!draft) return;
    const sequence = (draftState.validationSequence || 0) + 1;
    draftState.validationSequence = sequence;
    draftState.validationPending = true;
    draftState.validationError = false;
    refreshValidationPanel();
    try {
        const response = await fetch(`${API}/api/drafts/validate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(draftDocumentPayload(draft)),
        });
        if (!response.ok) throw new Error('validation unavailable');
        const issues = await response.json();
        if (sequence !== draftState.validationSequence) return;
        draft.issues = issues;
        draftState.validationError = false;
    } catch (error) {
        if (sequence !== draftState.validationSequence) return;
        draftState.validationError = true;
    } finally {
        if (sequence === draftState.validationSequence) {
            draftState.validationPending = false;
            refreshValidationPanel();
        }
    }
}

function laneStorageKey(draft) {
    return `authoring-lane-set:${draft.id}:${draft.revision}`;
}

function draftBatchStorageKey(draft) {
    return `authoring-draft-batch:${draft.id}:${draft.revision}`;
}

function adapterIsCodex(adapter) {
    const identity = `${adapter?.id || ''} ${adapter?.display_name || ''}`.toLowerCase();
    return identity.includes('codex');
}

function laneOperationIsCurrent(sequence, draft) {
    return draftState.laneMode && sequence === draftState.laneSequence
        && draftState.laneTargetId === draft.id
        && (draftState.laneTargetRevision == null || draftState.laneTargetRevision === draft.revision)
        && draftState.active?.id === draft.id && draftState.active?.revision === draft.revision;
}

async function enterLaneMode() {
    const draft = draftState.active;
    if (!draft || draftState.dirty || draft.validation_status !== 'ready' || blockingDraftIssues(draft).length) return;
    stopDraftBatchUpdates();
    draftState.laneSet = null;
    draftState.laneBinding = null;
    draftState.laneExecution = null;
    draftState.laneHistory = [];
    draftState.laneHistoryReadError = false;
    draftState.laneEventGeneration = 0;
    draftState.lanePending = false;
    draftState.lanePendingById = {};
    draftState.laneConversationAttemptById = {};
    draftState.laneBuildExpandedById = {};
    draftState.laneReadError = false;
    draftState.laneNeedsRefresh = false;
    draftState.laneSelection = [];
    draftState.laneNewBuildOpen = false;
    draftState.laneNewBuildAdapterId = '';
    draftState.laneAdapterProbeSequence += 1;
    draftState.laneAdapterCheckingId = '';
    draftState.laneBatch = null;
    draftState.laneBatchAdapterIds = [];
    draftState.laneBatchModelByHarness = {};
    draftState.laneBatchPickerAdapterId = '';
    draftState.laneBatchThroughRound = null;
    draftState.laneBatchPending = false;
    draftState.laneBatchError = '';
    draftState.laneMode = true;
    draftState.laneTargetId = draft.id;
    draftState.laneTargetRevision = draft.revision;
    draftState.laneSelection = draftState.laneSelection || [];
    draftState.laneAdapters = [];
    draftState.laneStatus = '\u6b63\u5728\u8bfb\u53d6 Harness \u4e0e Model \u6e05\u5355\u2026';
    renderLaneWorkspace();
    const sequence = ++draftState.laneSequence;
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/adapters?revision=${encodeURIComponent(draft.revision)}&probe=false`);
        if (!laneOperationIsCurrent(sequence, draft)) return;
        if (!response.ok) throw new Error('adapter discovery failed');
        const data = await response.json();
        if (!laneOperationIsCurrent(sequence, draft)) return;
        draftState.laneAdapters = data.adapters || [];
        const selectable = draftState.laneAdapters.filter(laneAdapterSelectable).length;
        draftState.laneNeedsRefresh = false;
        draftState.laneStatus = data.registry_status === 'empty'
            ? '\u5c1a\u672a\u6ce8\u518c\u9002\u914d\u5668\uff0c\u8bf7\u6ce8\u518c Codex \u540e\u91cd\u8bd5\u3002'
            : data.registry_status === 'unavailable'
            ? '\u6ca1\u6709\u53ef\u7528\u4e8e\u521d\u59cb\u5316\u7684\u9002\u914d\u5668\uff1b\u8bf7\u6ce8\u518c\u6216\u542f\u7528 Codex\uff0c\u4e5f\u53ef\u5237\u65b0\u67e5\u770b\u539f\u56e0\u3002'
            : `\u5df2\u8bfb\u53d6 ${selectable} \u4e2a\u53ef\u9009\u914d\u7f6e\uff1b\u8bf7\u5728\u53f3\u4fa7\u9009\u62e9 Harness \u548c Model\u3002`;
        const storedBinding = localStorage.getItem(laneStorageKey(draft));
        if (storedBinding) await reopenLaneSet(storedBinding, sequence, draft);
        else await recoverCurrentLaneSet(sequence, draft);
        await loadLaneHistory(sequence, draft);
        await recoverDraftBatch(draft);
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) {
            draftState.laneNeedsRefresh = true;
            draftState.laneStatus = '\u65e0\u6cd5\u8bfb\u53d6\u9002\u914d\u5668\u72b6\u6001\u3002\u4e0d\u4f1a\u521b\u5efa\u4efb\u4f55 Lane\u3002\u8bf7\u68c0\u67e5\u8fde\u63a5\u540e\u91cd\u8bd5\u3002';
        }
    }
    if (laneOperationIsCurrent(sequence, draft)) renderLaneWorkspace();
}

function laneBindingForSelection(laneSet, draft, adapters) {
    return {
        version: 1,
        lane_set_id: laneSet.id,
        expected_lane_count: adapters.length,
        draft_id: draft.id,
        draft_revision: draft.revision,
        adapter_ids: adapters.map(adapter => adapter.id),
    };
}

function storedLaneBinding(value) {
    try {
        const binding = JSON.parse(value);
        return binding && typeof binding === 'object' && !Array.isArray(binding) ? binding : null;
    } catch (_) {
        return null;
    }
}

function responseLaneBinding(laneSet, draft) {
    return laneBindingForSelection(laneSet, draft, Array.isArray(laneSet?.lanes)
        ? laneSet.lanes.map(lane => ({id: lane?.adapter?.id})) : []);
}

async function reopenLaneSet(storedValue, sequence = ++draftState.laneSequence, draft = draftState.active) {
    try {
        const persistedBinding = storedLaneBinding(storedValue);
        const laneSetId = persistedBinding?.lane_set_id || storedValue;
        if (typeof laneSetId !== 'string' || !laneSetId) throw new Error('invalid lane binding');
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(laneSetId)}`);
        if (!laneOperationIsCurrent(sequence, draft)) return;
        if (!response.ok) throw new Error('lane reopen failed');
        const laneSet = await response.json();
        const responseBinding = responseLaneBinding(laneSet, draft);
        const binding = persistedBinding && laneSetIsComplete(laneSet, persistedBinding, draft)
            ? persistedBinding : responseBinding;
        if (!laneOperationIsCurrent(sequence, draft) || !laneSetIsComplete(laneSet, binding, draft)) throw new Error('incomplete lane reopen');
        localStorage.setItem(laneStorageKey(draft), JSON.stringify(binding));
        draftState.laneSet = laneSet;
        draftState.laneBinding = binding;
        await loadLaneExecution(draft, sequence);
        draftState.laneNeedsRefresh = false;
        draftState.laneStatus = '';
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) {
            localStorage.removeItem(laneStorageKey(draft));
            draftState.laneNeedsRefresh = true;
            draftState.laneStatus = '\u65e0\u6cd5\u91cd\u65b0\u6253\u5f00\u5df2\u521d\u59cb\u5316\u7684 Lane\u3002';
        }
    }
}

async function recoverCurrentLaneSet(sequence, draft) {
    const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets?revision=${encodeURIComponent(draft.revision)}`);
    if (!laneOperationIsCurrent(sequence, draft) || response.status === 404) return;
    if (!response.ok) throw new Error('lane recovery failed');
    const laneSet = await response.json();
    const binding = responseLaneBinding(laneSet, draft);
    if (!laneOperationIsCurrent(sequence, draft) || !laneSetIsComplete(laneSet, binding, draft)) throw new Error('incomplete lane recovery');
    localStorage.setItem(laneStorageKey(draft), JSON.stringify(binding));
    draftState.laneSet = laneSet;
    draftState.laneBinding = binding;
    await loadLaneExecution(draft, sequence);
    draftState.laneNeedsRefresh = false;
    draftState.laneStatus = '';
    draftState.laneNewBuildOpen = false;
    draftState.laneNewBuildAdapterId = '';
    draftState.laneAdapterProbeSequence += 1;
    draftState.laneAdapterCheckingId = '';
}

async function loadLaneHistory(sequence, draft) {
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-set-history`);
        if (!laneOperationIsCurrent(sequence, draft)) return;
        if (!response.ok) throw new Error('lane history failed');
        const laneSets = await response.json();
        const historical = (Array.isArray(laneSets) ? laneSets : []).filter(laneSet =>
            laneSet?.draft_id === draft.id && laneSet?.initialization_state === 'ready'
            && laneSet.id !== draftState.laneSet?.id && Array.isArray(laneSet.lanes));
        const records = await Promise.all(historical.map(async laneSet => {
            const executionResponse = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(laneSet.id)}/execution`);
            if (!executionResponse.ok) return null;
            const execution = await executionResponse.json();
            return execution?.draft_id === draft.id && execution?.lane_set_id === laneSet.id
                ? {laneSet, execution} : null;
        }));
        if (!laneOperationIsCurrent(sequence, draft)) return;
        draftState.laneHistory = records.filter(Boolean);
        draftState.laneHistoryReadError = false;
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) draftState.laneHistoryReadError = true;
    }
}

function resetLaneMode() {
    stopLaneExecutionUpdates();
    stopDraftBatchUpdates();
    draftState.laneSequence += 1;
    draftState.laneMode = false;
    draftState.laneTargetId = null;
    draftState.laneTargetRevision = null;
    draftState.laneSet = null;
    draftState.laneBinding = null;
    draftState.laneExecution = null;
    draftState.laneHistory = [];
    draftState.laneHistoryReadError = false;
    draftState.lanePending = false;
    draftState.laneNeedsRefresh = false;
    draftState.laneStatus = '';
    draftState.laneNewBuildOpen = false;
    draftState.laneNewBuildAdapterId = '';
    draftState.laneBuildExpandedById = {};
    draftState.laneAdapterProbeSequence += 1;
    draftState.laneAdapterCheckingId = '';
    draftState.laneBatch = null;
    draftState.laneBatchAdapterIds = [];
    draftState.laneBatchModelByHarness = {};
    draftState.laneBatchPickerAdapterId = '';
    draftState.laneBatchThroughRound = null;
    draftState.laneBatchPending = false;
    draftState.laneBatchError = '';
}

function leaveLaneMode() {
    resetLaneMode();
    draftState.authoringStage = 'tasks';
    syncAuthoringStageShell();
    renderDraftWorkspace();
}

function laneSelections() {
    return draftState.laneSelection.map(id => draftState.laneAdapters.find(adapter => adapter.id === id)).filter(Boolean);
}

function laneSetIsComplete(laneSet, binding, draft) {
    const namespaceKinds = ['workspace', 'state', 'log', 'checkpoint'];
    const expectedCount = binding?.expected_lane_count;
    const opaqueNamespace = value => typeof value === 'string' && value.length > 0
        && !/[\\/]|^[A-Za-z]:|(^|\\.)\\.($|\\.)/.test(value);
    const frozen = laneSet?.frozen_snapshot;
    if (!Number.isInteger(expectedCount) || expectedCount < 1 || expectedCount > MAX_HARNESS_BUILDS_PER_LANE_SET
        || binding?.version !== 1 || binding?.draft_id !== draft?.id || binding?.draft_revision !== draft?.revision
        || binding?.lane_set_id !== laneSet?.id || !Array.isArray(binding?.adapter_ids)
        || binding.adapter_ids.length !== expectedCount || new Set(binding.adapter_ids).size !== expectedCount
        || laneSet?.initialization_state !== 'ready' || laneSet?.draft_id !== draft?.id || laneSet?.draft_revision !== draft?.revision
        || laneSet?.expected_lane_count !== expectedCount || !Array.isArray(laneSet?.lanes) || laneSet.lanes.length !== expectedCount
        || !frozen || frozen.id !== draft.id || frozen.revision !== draft.revision || typeof frozen.title !== 'string' || !Array.isArray(frozen.rounds)) return false;
    const laneIds = new Set(); const adapterIds = new Set(); const namespaces = new Set();
    return laneSet.lanes.every((lane, index) => {
        const adapter = lane?.adapter;
        if (!lane || lane.ordinal !== index + 1 || lane.label !== `Lane ${index + 1}`
            || typeof lane.id !== 'string' || laneIds.has(lane.id) || typeof adapter?.id !== 'string'
            || adapterIds.has(adapter.id) || adapter.id !== binding.adapter_ids[index]
            || (adapter.display_name !== undefined && typeof adapter.display_name !== 'string')
            || (adapter.kind !== undefined && typeof adapter.kind !== 'string') || typeof adapter.version !== 'string'
            || (adapter.execution_eligible !== undefined && typeof adapter.execution_eligible !== 'boolean')
            || typeof lane.created_at !== 'string' || !lane.namespaces) return false;
        laneIds.add(lane.id); adapterIds.add(adapter.id);
        return namespaceKinds.every(kind => {
            const value = lane.namespaces[kind];
            if (!opaqueNamespace(value) || namespaces.has(value)) return false;
            namespaces.add(value); return true;
        });
    }) && namespaces.size === expectedCount * namespaceKinds.length;
}

function laneStateFor(lane, execution = draftState.laneExecution) {
    return execution?.lanes?.find(item => item.lane_id === lane.id)
        || {lane_id: lane.id, status: 'ready', attempts: [], checkpoints: [], available_actions: ['start'], next_round_position: 1, state_generation: 0};
}

function chineseLaneStatus(status, round) {
    const names = {ready: '\u5c31\u7eea', starting: '\u6b63\u5728\u542f\u52a8', running: '\u8fd0\u884c\u4e2d', cancelling: '\u6b63\u5728\u53d6\u6d88', publishing: '\u6b63\u5728\u53d1\u5e03', succeeded: '\u5df2\u5b8c\u6210', failed: '\u672a\u5b8c\u6210', cancelled: '\u5df2\u53d6\u6d88', timed_out: '\u8d85\u65f6', interrupted: '\u5df2\u4e2d\u65ad', blocked: '\u5df2\u963b\u6b62', stale: '\u72b6\u6001\u8fc7\u671f'};
    return `\u7b2c ${round} \u8f6e\uff1a${names[status] || '\u72b6\u6001\u672a\u77e5'}`;
}

function laneStatusRound(state) {
    const checkpoints = Array.isArray(state?.checkpoints) ? state.checkpoints : [];
    const completedRound = checkpoints.reduce((latest, checkpoint) => checkpoint.publish_state === 'ready'
        ? Math.max(latest, Number(checkpoint.round_position) || 0) : latest, 0);
    if (state?.status === 'succeeded' && completedRound > 0) return completedRound;
    const attemptRound = Number(state?.attempts?.[0]?.round_position);
    if (Number.isInteger(attemptRound) && attemptRound > 0) return attemptRound;
    return Math.max(1, Number(state?.next_round_position) || 1);
}

function shortHash(value) {
    return typeof value === 'string' && value.length > 12 ? `${value.slice(0, 12)}\u2026` : (value || '\u672a\u77e5');
}

function setLanePending(laneId, pending) {
    draftState.lanePendingById = {...draftState.lanePendingById, [laneId]: pending};
}

function previewUrlIsSafe(value) {
    try { return new URL(value).origin === previewOrigin; } catch (_) { return false; }
}

function checkpointEntrySegments(value) {
    if (typeof value !== 'string' || value === '' || value.startsWith('/') || value.includes('\\') || /^[A-Za-z]:/.test(value)) return null;
    const segments = value.split('/');
    return segments.every(segment => segment && segment !== '.' && segment !== '..') ? segments : null;
}

function previewUrlMatchesCheckpoint(value, checkpoint) {
    const entry = checkpoint?.entry_path;
    // A checkpoint carrying no entry value falls back to the root entry name, which is exactly the
    // check this guard has always made; an entry that is present but malformed is refused outright
    // so a hostile value can never be laundered into a match.
    const segments = typeof entry === 'string' && entry !== '' ? checkpointEntrySegments(entry) : ['index.html'];
    if (!segments) return false;
    try {
        const url = new URL(value);
        const suffix = [encodeURIComponent(checkpoint.id), ...segments.map(encodeURIComponent)].join('/');
        return url.origin === previewOrigin && url.pathname.endsWith(`/${suffix}`);
    } catch (_) { return false; }
}

function executionProjectionIsCurrent(projection, draft) {
    return projection?.draft_id === draft.id && projection?.draft_revision === draft.revision
        && projection?.lane_set_id === draftState.laneSet?.id && laneOperationIsCurrent(draftState.laneSequence, draft);
}

function appendLaneAction(row, label, ui, describedBy, onClick, destructive = false) {
    const button = document.createElement('button'); button.type = 'button'; button.textContent = label;
    button.dataset.ui = ui; button.setAttribute('aria-describedby', describedBy);
    if (destructive) button.className = 'destructive'; else button.className = 'primary';
    button.addEventListener('click', onClick); row.appendChild(button); return button;
}

function boundedBuildText(value, limit = 12000) {
    const text = typeof value === 'string' ? value : value == null ? '' : JSON.stringify(value, null, 2);
    return text.length <= limit ? text : `[Earlier output omitted]\n${text.slice(-limit)}`;
}

function buildConversationToolLabel(item) {
    const type = String(item?.type || 'tool');
    if (type === 'command_execution') {
        let command = String(item.command || '').replace(/\s+/g, ' ').trim();
        const inner = command.match(/\s-(?:command|c)\s+(['"])(.*)\1$/i);
        if (inner) command = inner[2].trim();
        if (command.length > 72) command = `${command.slice(0, 69).trimEnd()}...`;
        return command ? `Run · ${command}` : 'Run command';
    }
    if (type === 'file_change') {
        const changes = Array.isArray(item.changes) ? item.changes : [];
        if (changes.length === 1) {
            const name = String(changes[0]?.path || 'file').split(/[\\/]/).pop();
            return `Edit · ${name}`;
        }
        return changes.length ? `Edit · ${changes.length} files` : 'Edit files';
    }
    if (type === 'mcp_tool_call') {
        const tool = String(item.tool || item.name || 'tool'); const server = String(item.server || '');
        return server ? `${server} · ${tool}` : tool;
    }
    return type.replaceAll('_', ' ').replace(/\b\w/g, letter => letter.toUpperCase());
}

function buildConversationItemState(eventType, item) {
    const status = String(item?.status || '').toLowerCase(); const exitCode = item?.exit_code;
    if (['failed', 'error', 'cancelled'].includes(status) || (Number.isInteger(exitCode) && exitCode !== 0)) return 'error';
    if (eventType === 'item.completed' || ['completed', 'complete', 'success'].includes(status)) return 'complete';
    return 'running';
}

function cursorConversationTool(event) {
    if (event?.cloud_tool && typeof event.cloud_tool === 'object' && !Array.isArray(event.cloud_tool)) {
        const cloud = event.cloud_tool; const args = cloud.args && typeof cloud.args === 'object' ? cloud.args : {};
        const name = String(cloud.name || 'tool');
        let item = {type: name, arguments: args, result: cloud.result};
        if (/shell|terminal|command/i.test(name)) item = {...item, type: 'command_execution', command: args.command || args.cmd || JSON.stringify(args)};
        else if (/write|edit|delete/i.test(name)) item = {...item, type: 'file_change', changes: [{kind: name, path: args.path || args.file || ''}]};
        return {kind: 'tool', id: String(event.call_id || `cursor-tool-${Date.now()}`), label: buildConversationToolLabel(item), state: event.subtype === 'completed' ? 'complete' : 'running', item};
    }
    const call = event?.tool_call;
    if (!call || typeof call !== 'object' || Array.isArray(call)) return null;
    const key = Object.keys(call)[0]; const payload = call[key];
    if (!key || !payload || typeof payload !== 'object' || Array.isArray(payload)) return null;
    const args = payload.args && typeof payload.args === 'object' ? payload.args : {};
    const result = payload.result;
    let item = {type: key.replace(/ToolCall$/, '_tool_call').replace(/[A-Z]/g, letter => `_${letter.toLowerCase()}`).replace(/^_/, ''), arguments: args, result};
    if (/shell|terminal|command/i.test(key)) item = {...item, type: 'command_execution', command: args.command || args.cmd || args.script || JSON.stringify(args)};
    else if (/write|edit|delete/i.test(key)) item = {...item, type: 'file_change', changes: [{kind: key.replace(/ToolCall$/, ''), path: args.path || args.file || ''}]};
    return {kind: 'tool', id: String(event.call_id || `cursor-tool-${Date.now()}`), label: buildConversationToolLabel(item), state: event.subtype === 'completed' ? 'complete' : 'running', item};
}

function acpConversationTool(update, previous = null) {
    const rawInput = update.rawInput ?? previous?.item?.arguments ?? null;
    const rawOutput = update.rawOutput ?? previous?.item?.result ?? null;
    const kind = String(update.kind || previous?.item?.acpKind || 'tool');
    const title = String(update.title || previous?.item?.title || '');
    const command = rawInput?.command || rawInput?.cmd || title;
    let item = {
        ...(previous?.item || {}), type: kind, acpKind: kind, title,
        status: update.status ?? previous?.item?.status,
        arguments: rawInput, result: rawOutput,
    };
    if (/execute|shell|terminal|command/i.test(kind) || command) {
        item = {...item, type: 'command_execution', command};
    } else if (/write|edit|delete|file/i.test(kind)) {
        const path = rawInput?.path || rawInput?.file || '';
        item = {...item, type: 'file_change', changes: [{kind, path}]};
    }
    if (rawOutput && typeof rawOutput === 'object' && !Array.isArray(rawOutput)) {
        item.aggregated_output = rawOutput.formatted_output ?? item.aggregated_output;
        item.exit_code = rawOutput.exit_code ?? item.exit_code;
    }
    const state = buildConversationItemState(
        String(update.sessionUpdate || ''),
        {...item, status: update.status ?? item.status},
    );
    return {
        kind: 'tool', id: String(update.toolCallId || previous?.id || 'acp-tool'),
        label: title || previous?.label || buildConversationToolLabel(item), state, item,
    };
}

function parseBuildConversation(lines) {
    const entries = []; const positions = new Map(); let parsedEvent = false;
    lines.forEach((line, eventNumber) => {
        let event;
        try { event = JSON.parse(line); } catch (_) { return; }
        if (!event || typeof event !== 'object' || Array.isArray(event)) return;
        parsedEvent = true;
        const eventType = String(event.type || ''); const item = event.item;
        if (['item.started', 'item.completed'].includes(eventType) && item && typeof item === 'object' && !Array.isArray(item)) {
            const id = String(item.id || `event-${eventNumber}`); let entry;
            if (item.type === 'agent_message') {
                const text = String(item.text || '').trim(); if (!text) return;
                entry = {kind: 'assistant', id, text};
            } else {
                entry = {kind: 'tool', id, label: buildConversationToolLabel(item), state: buildConversationItemState(eventType, item), item};
            }
            if (positions.has(id)) entries[positions.get(id)] = entry;
            else { positions.set(id, entries.length); entries.push(entry); }
            return;
        }
        if (eventType === 'acp_session_update') {
            const update = event.update;
            if (!update || typeof update !== 'object' || Array.isArray(update)) return;
            const updateType = String(update.sessionUpdate || '');
            if (updateType === 'agent_message_chunk') {
                const delta = update.content?.type === 'text' && typeof update.content.text === 'string'
                    ? update.content.text : '';
                if (!delta) return;
                const id = String(update.messageId || 'acp-agent-message');
                if (positions.has(id)) entries[positions.get(id)].text += delta;
                else { positions.set(id, entries.length); entries.push({kind: 'assistant', id, text: delta}); }
                return;
            }
            if (['tool_call', 'tool_call_update'].includes(updateType) && update.toolCallId) {
                const id = String(update.toolCallId);
                const previous = positions.has(id) ? entries[positions.get(id)] : null;
                const entry = acpConversationTool(update, previous);
                if (positions.has(id)) entries[positions.get(id)] = entry;
                else { positions.set(id, entries.length); entries.push(entry); }
                return;
            }
        }
        if (eventType === 'assistant') {
            const content = event.message?.content; const delta = Array.isArray(content)
                ? content.filter(part => part?.type === 'text' && typeof part.text === 'string').map(part => part.text).join('') : '';
            if (!delta) return;
            const id = `cursor-assistant-${event.session_id || 'session'}`;
            if (positions.has(id)) entries[positions.get(id)].text += delta;
            else { positions.set(id, entries.length); entries.push({kind: 'assistant', id, text: delta}); }
            return;
        }
        if (eventType === 'tool_call') {
            const entry = cursorConversationTool(event); if (!entry) return;
            if (positions.has(entry.id)) entries[positions.get(entry.id)] = entry;
            else { positions.set(entry.id, entries.length); entries.push(entry); }
            return;
        }
        if (eventType === 'result' && typeof event.result === 'string' && event.result.trim()
            && !entries.some(entry => entry.kind === 'assistant')) entries.push({kind: 'assistant', id: `cursor-result-${event.session_id || 'session'}`, text: event.result.trim()});
        if (['error', 'turn.failed'].includes(eventType)) entries.push({kind: 'error', text: String(event.message || event.error || 'Agent failed.')});
        else if (eventType === 'result' && event.is_error) entries.push({kind: 'error', text: String(event.result || 'Cursor failed.')});
        else if (eventType === 'goal.terminal') entries.push({kind: 'goal', state: event.goal_status === 'complete' ? 'complete' : 'error', text: String(event.message || `Goal ${event.goal_status || 'unknown'}`)});
    });
    if (!entries.length && lines.length) {
        entries.push({kind: parsedEvent ? 'notice' : 'assistant', text: parsedEvent ? 'Agent session started. Waiting for output...' : lines.join('\n'), legacy: !parsedEvent});
    }
    return entries;
}

function appendBuildCode(parent, value, className = '') {
    if (value == null || value === '') return;
    const code = document.createElement('pre'); code.className = className; code.textContent = boundedBuildText(value); parent.appendChild(code);
}

function renderBuildConversationTool(entry) {
    const details = document.createElement('details'); details.className = `build-tool build-tool-${entry.state}`; details.dataset.eventId = entry.id;
    details.open = ['running', 'error'].includes(entry.state);
    const summary = document.createElement('summary'); summary.textContent = entry.label; details.appendChild(summary);
    const item = entry.item || {};
    appendBuildCode(details, item.command, 'build-tool-command');
    if (Array.isArray(item.changes) && item.changes.length) appendBuildCode(details, item.changes.map(change => `${change?.kind || 'change'}: ${change?.path || ''}`).join('\n'));
    appendBuildCode(details, item.aggregated_output || item.output);
    for (const [label, field] of [['Arguments', 'arguments'], ['Result', 'result']]) {
        if (item[field] == null || item[field] === '') continue;
        const caption = document.createElement('span'); caption.className = 'build-tool-caption'; caption.textContent = label; details.appendChild(caption);
        appendBuildCode(details, item[field]);
    }
    if (item.error) { const error = document.createElement('p'); error.className = 'build-conversation-error'; error.textContent = boundedBuildText(item.error); details.appendChild(error); }
    if (item.exit_code != null) { const exit = document.createElement('span'); exit.className = 'build-tool-caption'; exit.textContent = `Exit code: ${item.exit_code}`; details.appendChild(exit); }
    return details;
}

function buildAttemptResultText(attempt, roundPosition) {
    const status = attempt?.status || 'ready';
    if (status === 'succeeded') return `第 ${roundPosition} 轮构建完成`;
    if (['starting', 'running'].includes(status)) return `第 ${roundPosition} 轮正在构建`;
    if (status === 'publishing') return `第 ${roundPosition} 轮正在发布 Checkpoint`;
    if (status === 'ready') return `第 ${roundPosition} 轮尚未开始`;
    if (status === 'interrupted') return `第 ${roundPosition} 轮已中断`;
    if (status === 'cancelled' || status === 'cancelling') return `第 ${roundPosition} 轮已取消`;
    if (status === 'timed_out') return `第 ${roundPosition} 轮构建超时`;
    return `第 ${roundPosition} 轮构建失败`;
}

function renderBuildConversation(draft, lane, attempt, checkpoint, roundPosition, lines, omitted, navigation = {}) {
    const section = document.createElement('section'); section.className = 'build-conversation'; section.dataset.ui = 'build-conversation';
    section.setAttribute('aria-label', `${lane.label} 第 ${roundPosition} 轮 Build conversation`);
    const heading = document.createElement('div'); heading.className = 'build-conversation-heading';
    const titleRow = document.createElement('div'); titleRow.className = 'build-conversation-title-row';
    const title = document.createElement('h4'); title.textContent = 'Build conversation'; titleRow.appendChild(title);
    const arrows = document.createElement('div'); arrows.className = 'build-conversation-arrows'; arrows.setAttribute('aria-label', '切换 Build conversation');
    const appendArrow = (label, ui, target) => {
        const button = document.createElement('button'); button.type = 'button'; button.textContent = label; button.dataset.ui = ui; button.disabled = !target;
        const targetLabel = target ? `第 ${target.round_position} 轮 Attempt ${target.attempt_ordinal || 1}` : '没有更多对话';
        button.setAttribute('aria-label', `${label === '←' ? '上一条' : '下一条'} Build conversation：${targetLabel}`); button.title = button.getAttribute('aria-label');
        if (target) button.addEventListener('click', () => navigation.onSelect?.(target.id));
        arrows.appendChild(button);
    };
    appendArrow('←', 'conversation-previous', navigation.previous);
    appendArrow('→', 'conversation-next', navigation.next);
    titleRow.appendChild(arrows);
    const parsed = parseBuildConversation(lines); const assistantCount = parsed.filter(entry => entry.kind === 'assistant').length; const toolCount = parsed.filter(entry => entry.kind === 'tool').length;
    const count = document.createElement('span'); count.textContent = `${assistantCount} 条 Agent 回复 · ${toolCount} 个工具调用`; heading.append(titleRow, count); section.appendChild(heading);
    const timeline = document.createElement('ol'); timeline.className = 'build-conversation-timeline';
    const userItem = document.createElement('li'); userItem.className = 'build-message build-message-user'; userItem.dataset.messageRole = 'user';
    const userBadge = document.createElement('span'); userBadge.className = 'build-message-badge'; userBadge.textContent = `用户 · 第 ${roundPosition} 轮`;
    const prompt = draft.rounds[roundPosition - 1]?.prompt || '暂无可显示的提示词'; const preview = document.createElement('p'); preview.textContent = prompt.length > 280 ? `${prompt.slice(0, 277)}...` : prompt;
    const fullInput = document.createElement('details'); fullInput.className = 'lane-prompt conversation-full-input';
    const fullSummary = document.createElement('summary'); fullSummary.textContent = `查看完整输入 · ${prompt.length.toLocaleString()} 字符`; const fullText = document.createElement('pre'); fullText.textContent = prompt; fullInput.append(fullSummary, fullText);
    userItem.append(userBadge, preview, fullInput); timeline.appendChild(userItem);
    parsed.forEach(entry => {
        const item = document.createElement('li');
        if (entry.kind === 'assistant') {
            item.className = 'build-message build-message-assistant'; item.dataset.messageRole = 'assistant'; if (entry.legacy) item.dataset.format = 'legacy';
            const badge = document.createElement('span'); badge.className = 'build-message-badge'; badge.textContent = entry.legacy ? 'Agent 输出' : laneAdapterConfiguration(lane.adapter).harnessLabel;
            const message = document.createElement('pre'); message.textContent = entry.text; item.append(badge, message);
        } else if (entry.kind === 'tool') { item.className = 'build-tool-row'; item.appendChild(renderBuildConversationTool(entry)); }
        else { item.className = `build-conversation-notice build-conversation-${entry.state || entry.kind}`; item.textContent = entry.text; }
        timeline.appendChild(item);
    });
    const result = document.createElement('li'); result.className = `build-conversation-result result-${attempt?.status || 'ready'}`; result.dataset.ui = 'conversation-result'; result.setAttribute('role', 'status');
    const resultTitle = document.createElement('strong'); resultTitle.textContent = buildAttemptResultText(attempt, roundPosition); result.appendChild(resultTitle);
    if (checkpoint) { const published = document.createElement('span'); published.dataset.ui = 'conversation-checkpoint'; published.textContent = `cp${roundPosition} · 已发布 · ${checkpoint.file_count ?? 0} 个文件 · ${shortHash(checkpoint.artifact_sha256)}`; result.appendChild(published); }
    timeline.appendChild(result); section.appendChild(timeline);
    const raw = document.createElement('details'); raw.className = 'raw-build-log'; raw.dataset.ui = 'raw-build-log';
    const rawSummary = document.createElement('summary'); rawSummary.textContent = `原始日志 · ${attempt?.bounded_log?.line_count ?? lines.length} 行${omitted ? ' · 已截断' : ''}`; raw.appendChild(rawSummary);
    if (omitted) { const notice = document.createElement('p'); notice.className = 'lane-log-truncated'; notice.textContent = `较早输出已省略；当前仅显示最后 ${lines.length} 行或 24 KiB。`; raw.appendChild(notice); }
    const log = document.createElement('pre'); log.className = 'lane-execution-log'; log.dataset.ui = 'live-log'; log.tabIndex = 0; log.setAttribute('role', 'log'); log.setAttribute('aria-live', 'off'); log.setAttribute('aria-label', `${lane.label} 第 ${roundPosition} 轮的原始输出`); log.textContent = lines.length ? lines.join('\n') : `正在等待第 ${roundPosition} 轮输出…`; raw.appendChild(log); section.appendChild(raw);
    return section;
}

function renderBuildSessionConversation(draft, lane, attempts, checkpoints, fallbackRound, selectedAttemptId, onSelect) {
    const ordered = [...attempts].sort((left, right) => (
        (Number(left.round_position) || 0) - (Number(right.round_position) || 0)
        || (Number(left.attempt_ordinal) || 0) - (Number(right.attempt_ordinal) || 0)
        || String(left.created_at || '').localeCompare(String(right.created_at || ''))
    ));
    if (!ordered.length) ordered.push({
        id: `pending-round-${fallbackRound}`, round_position: fallbackRound,
        attempt_ordinal: 1, status: 'ready', log_tail: [], bounded_log: {},
    });
    const selected = ordered.find(attempt => attempt.id === selectedAttemptId) || ordered[ordered.length - 1];
    const selectedIndex = ordered.findIndex(attempt => attempt.id === selected.id);
    const section = document.createElement('section');
    section.className = 'build-conversation build-session-conversation';
    section.dataset.ui = 'build-conversation';
    section.setAttribute('aria-label', `${lane.label} 完整 Build conversation`);

    const parsedByAttempt = new Map(ordered.map(attempt => [
        attempt.id, parseBuildConversation(Array.isArray(attempt.log_tail) ? attempt.log_tail : []),
    ]));
    const assistantCount = [...parsedByAttempt.values()].flat().filter(entry => entry.kind === 'assistant').length;
    const toolCount = [...parsedByAttempt.values()].flat().filter(entry => entry.kind === 'tool').length;
    const heading = document.createElement('div'); heading.className = 'build-conversation-heading';
    const titleRow = document.createElement('div'); titleRow.className = 'build-conversation-title-row';
    const title = document.createElement('h4'); title.textContent = 'Build conversation'; titleRow.appendChild(title);
    const arrows = document.createElement('div'); arrows.className = 'build-conversation-arrows'; arrows.setAttribute('aria-label', '跳转 Build conversation');
    const appendArrow = (label, ui, direction) => {
        const button = document.createElement('button'); button.type = 'button'; button.textContent = label;
        button.dataset.ui = ui; button.dataset.direction = String(direction);
        button.disabled = selectedIndex + direction < 0 || selectedIndex + direction >= ordered.length;
        button.setAttribute('aria-label', `${label === '←' ? '上一条' : '下一条'} Build conversation`);
        button.title = button.getAttribute('aria-label');
        button.addEventListener('click', () => {
            const currentId = roundNavigation.querySelector('[aria-current="true"]')?.dataset.conversationAttempt;
            const currentIndex = ordered.findIndex(attempt => attempt.id === currentId);
            const target = ordered[currentIndex + direction]; if (target) onSelect?.(target.id);
        });
        arrows.appendChild(button);
    };
    appendArrow('←', 'conversation-previous', -1);
    appendArrow('→', 'conversation-next', 1);
    titleRow.appendChild(arrows);
    const count = document.createElement('span');
    count.textContent = `${ordered.length} 个 Attempt · ${assistantCount} 条 Agent 回复 · ${toolCount} 个工具调用`;
    heading.append(titleRow, count); section.appendChild(heading);

    const roundNavigation = document.createElement('nav');
    roundNavigation.className = 'build-conversation-rounds'; roundNavigation.setAttribute('aria-label', '按轮次跳转');
    ordered.forEach(attempt => {
        const button = document.createElement('button'); button.type = 'button'; button.dataset.ui = 'conversation-round-jump';
        button.dataset.conversationAttempt = attempt.id; button.dataset.round = String(attempt.round_position || fallbackRound);
        button.textContent = `第 ${attempt.round_position || fallbackRound} 轮${Number(attempt.attempt_ordinal) > 1 ? ` · Retry ${attempt.attempt_ordinal}` : ''}`;
        button.setAttribute('aria-current', String(attempt.id === selected.id));
        button.addEventListener('click', () => onSelect?.(attempt.id)); roundNavigation.appendChild(button);
    });
    section.appendChild(roundNavigation);

    const timeline = document.createElement('ol'); timeline.className = 'build-conversation-timeline';
    ordered.forEach(attempt => {
        const roundPosition = Number(attempt.round_position) || fallbackRound;
        const prompt = draft.rounds[roundPosition - 1]?.prompt || '暂无可显示的提示词';
        const userItem = document.createElement('li');
        userItem.className = 'build-message build-message-user build-conversation-round-start';
        userItem.dataset.ui = 'conversation-round-start'; userItem.dataset.messageRole = 'user';
        userItem.dataset.conversationAttempt = attempt.id; userItem.dataset.round = String(roundPosition);
        const userBadge = document.createElement('span'); userBadge.className = 'build-message-badge';
        userBadge.textContent = `用户 · 第 ${roundPosition} 轮${Number(attempt.attempt_ordinal) > 1 ? ` · Attempt ${attempt.attempt_ordinal}` : ''}`;
        const preview = document.createElement('p'); preview.textContent = prompt.length > 280 ? `${prompt.slice(0, 277)}...` : prompt;
        const fullInput = document.createElement('details'); fullInput.className = 'lane-prompt conversation-full-input';
        const fullSummary = document.createElement('summary'); fullSummary.textContent = `查看完整输入 · ${prompt.length.toLocaleString()} 字符`;
        const fullText = document.createElement('pre'); fullText.textContent = prompt; fullInput.append(fullSummary, fullText);
        userItem.append(userBadge, preview, fullInput); timeline.appendChild(userItem);

        (parsedByAttempt.get(attempt.id) || []).forEach(entry => {
            const item = document.createElement('li'); item.dataset.conversationAttempt = attempt.id;
            if (entry.kind === 'assistant') {
                item.className = 'build-message build-message-assistant'; item.dataset.messageRole = 'assistant';
                if (entry.legacy) item.dataset.format = 'legacy';
                const badge = document.createElement('span'); badge.className = 'build-message-badge';
                badge.textContent = entry.legacy ? 'Agent 输出' : laneAdapterConfiguration(lane.adapter).harnessLabel;
                const message = document.createElement('pre'); message.textContent = entry.text; item.append(badge, message);
            } else if (entry.kind === 'tool') {
                item.className = 'build-tool-row'; item.appendChild(renderBuildConversationTool(entry));
            } else {
                item.className = `build-conversation-notice build-conversation-${entry.state || entry.kind}`; item.textContent = entry.text;
            }
            timeline.appendChild(item);
        });

        const result = document.createElement('li');
        result.className = `build-conversation-result result-${attempt.status || 'ready'}`;
        result.dataset.ui = 'conversation-result'; result.dataset.conversationAttempt = attempt.id;
        result.setAttribute('role', 'status');
        const resultTitle = document.createElement('strong'); resultTitle.textContent = buildAttemptResultText(attempt, roundPosition); result.appendChild(resultTitle);
        const checkpoint = checkpoints.find(item => item.publish_state === 'ready' && (
            item.attempt_id ? item.attempt_id === attempt.id : Number(item.round_position) === roundPosition
        ));
        if (checkpoint) {
            const published = document.createElement('span'); published.dataset.ui = 'conversation-checkpoint';
            published.textContent = `cp${roundPosition} · 已发布 · ${checkpoint.file_count ?? 0} 个文件 · ${shortHash(checkpoint.artifact_sha256)}`;
            result.appendChild(published);
        }
        timeline.appendChild(result);

        const allLines = Array.isArray(attempt.log_tail) ? attempt.log_tail : [];
        let rawLines = allLines.slice(-200); let omitted = Boolean(attempt.bounded_log?.truncated);
        while (rawLines.length && new TextEncoder().encode(rawLines.join('\n')).length > 24 * 1024) { rawLines = rawLines.slice(1); omitted = true; }
        const rawItem = document.createElement('li'); rawItem.className = 'build-conversation-raw'; rawItem.dataset.conversationAttempt = attempt.id;
        const raw = document.createElement('details'); raw.className = 'raw-build-log'; raw.dataset.ui = 'raw-build-log';
        const rawSummary = document.createElement('summary');
        rawSummary.textContent = `第 ${roundPosition} 轮原始日志 · ${attempt.bounded_log?.line_count ?? allLines.length} 行${omitted ? ' · 已截断' : ''}`;
        raw.appendChild(rawSummary);
        if (omitted) {
            const notice = document.createElement('p'); notice.className = 'lane-log-truncated';
            notice.textContent = `原始日志较早输出已省略；上方 conversation 仍按当前保留的结构化消息展示。`; raw.appendChild(notice);
        }
        const log = document.createElement('pre'); log.className = 'lane-execution-log'; log.dataset.ui = 'live-log';
        log.tabIndex = 0; log.setAttribute('role', 'log'); log.setAttribute('aria-live', 'off');
        log.setAttribute('aria-label', `${lane.label} 第 ${roundPosition} 轮的原始输出`);
        log.textContent = rawLines.length ? rawLines.join('\n') : `正在等待第 ${roundPosition} 轮输出…`;
        raw.appendChild(log); rawItem.appendChild(raw); timeline.appendChild(rawItem);
    });
    section.appendChild(timeline); return section;
}

function renderExecutionLaneCard(draft, lane, options = {}) {
    const laneSet = options.laneSet || draftState.laneSet;
    const execution = options.execution || draftState.laneExecution;
    const readOnly = Boolean(options.readOnly);
    const sourceDraft = readOnly && laneSet?.frozen_snapshot ? laneSet.frozen_snapshot : draft;
    const state = laneStateFor(lane, execution); const round = Math.max(1, state.next_round_position || 1);
    const total = sourceDraft.rounds?.length || draft.rounds.length; const attempts = Array.isArray(state.attempts) ? state.attempts : [];
    const checkpoints = Array.isArray(state.checkpoints) ? state.checkpoints : [];
    const completedRound = checkpoints.reduce((latest, checkpoint) => checkpoint.publish_state === 'ready' ? Math.max(latest, Number(checkpoint.round_position) || 0) : latest, 0);
    const statusRound = laneStatusRound(state);
    const pending = Boolean(draftState.lanePendingById[lane.id]);
    const selectedAttemptId = draftState.laneConversationAttemptById[lane.id] || attempts[0]?.id || null;
    const card = document.createElement('article'); card.className = 'execution-lane-card'; card.dataset.ui = 'execution-lane'; card.dataset.lane = lane.id; card.dataset.laneId = lane.id; card.dataset.round = String(round); card.dataset.attempt = attempts[0]?.id || '';
    const header = document.createElement('header'); header.className = 'execution-lane-heading';
    const title = document.createElement('h3'); title.textContent = `Harness Build ${options.buildNumber || lane.ordinal} \u00b7 ${lane.adapter.display_name || lane.adapter.id}`;
    const meta = document.createElement('p'); meta.className = 'lane-meta'; meta.textContent = readOnly
        ? `${lane.adapter.id} \u00b7 ${lane.adapter.version || '\u7248\u672c\u672a\u77e5'} \u00b7 \u4fee\u8ba2\u7248 ${laneSet?.draft_revision ?? '?'} \u00b7 \u5df2\u5b8c\u6210 ${completedRound} / ${total} \u8f6e`
        : `${lane.adapter.id} \u00b7 ${lane.adapter.version || '\u7248\u672c\u672a\u77e5'} \u00b7 \u7b2c ${round} / ${total} \u8f6e${attempts[0] ? ` \u00b7 Attempt ${attempts[0].attempt_ordinal || attempts.length}` : ''}`;
    const status = document.createElement('p'); status.className = `lane-state-chip state-${readOnly ? 'history' : state.status}`; status.dataset.ui = 'lane-status'; status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite'); status.setAttribute('aria-atomic', 'true');
    status.textContent = readOnly ? `\u5386\u53f2\u8bb0\u5f55 \u00b7 ${checkpoints.length} \u4e2a Checkpoint` : chineseLaneStatus(state.status, statusRound); status.setAttribute('aria-label', `${lane.label}\uff1a${status.textContent}`);
    const predecessorReady = round <= 1 || checkpoints.some(checkpoint => checkpoint.round_position === round - 1 && checkpoint.publish_state === 'ready' && checkpoint.preview_url);
    const source = document.createElement('p'); source.className = 'lane-source'; source.id = `lane-source-${lane.id}`; source.dataset.ui = 'round-source'; source.dataset.lane = lane.id; source.dataset.round = String(round);
    source.textContent = readOnly ? '\u53ea\u8bfb\u5386\u53f2 Build\uff1b\u9884\u89c8\u548c\u5bf9\u8bdd\u4e0d\u4f1a\u5f71\u54cd\u5f53\u524d Build' : round <= 1 ? '\u5df2\u521d\u59cb\u5316\u5de5\u4f5c\u533a' : predecessorReady ? `\u4ece cp${round - 1} \u7ee7\u7eed` : '\u7f3a\u5c11\u5df2\u9a8c\u8bc1\u7684\u4e0a\u4e00\u8f6e Checkpoint';
    const metaRow = document.createElement('div'); metaRow.className = 'lane-meta-row'; metaRow.append(meta, source);
    header.append(title, status, metaRow); card.appendChild(header);
    if (!readOnly && (state.status === 'blocked' || state.blocking_reason?.code === 'checkpoint_invalid' || !predecessorReady)) {
        const blocked = document.createElement('p'); blocked.className = 'lane-read-error'; blocked.dataset.ui = 'blocked-round'; blocked.textContent = '\u65e0\u6cd5\u9a8c\u8bc1 Checkpoint\uff1b\u672a\u63d0\u4f9b\u9884\u89c8\u3002'; card.appendChild(blocked);
        const invalid = document.createElement('span'); invalid.dataset.ui = 'checkpoint-invalid'; invalid.textContent = '\u65e0\u6cd5\u9a8c\u8bc1 Checkpoint'; blocked.appendChild(invalid);
    } else if (!readOnly && state.status === 'stale') {
        const stale = document.createElement('p'); stale.className = 'lane-read-error'; stale.dataset.ui = 'stale-state'; stale.textContent = 'Lane \u72b6\u6001\u5df2\u53d8\u5316\u3002\u8bf7\u5237\u65b0\u540e\u518d\u6267\u884c\u64cd\u4f5c\u3002'; card.appendChild(stale);
    }
    if (!readOnly && draftState.laneReadError) { const readError = document.createElement('p'); readError.className = 'lane-read-error'; readError.dataset.ui = 'lane-read-error'; readError.textContent = '\u65e0\u6cd5\u8bfb\u53d6 Lane \u6267\u884c\u72b6\u6001\u3002\u4e0d\u4f1a\u542f\u52a8\u6216\u8986\u76d6\u4efb\u4f55\u8f6e\u6b21\uff1b\u8bf7\u68c0\u67e5\u8fde\u63a5\u540e\u5237\u65b0\u3002'; card.appendChild(readError); }
    const actions = document.createElement('div'); actions.className = 'execution-lane-actions';
    const refreshOnly = draftState.laneReadError || ['publishing', 'blocked', 'stale'].includes(state.status) || state.blocking_reason?.code === 'checkpoint_invalid' || !predecessorReady;
    const busy = ['starting', 'running', 'cancelling'].includes(state.status);
    if (!readOnly) appendLaneAction(actions, '\u6253\u5f00 Workspace', 'open-workspace', source.id, trigger => openLaneWorkspace(draft, lane, trigger.currentTarget));
    if (!readOnly && (refreshOnly || state.available_actions?.includes('refresh_state'))) appendLaneAction(actions, '\u5237\u65b0 Lane \u72b6\u6001', 'refresh-lane', source.id, () => loadLaneExecution(draft));
    if (!readOnly && !refreshOnly && !pending && state.status !== 'cancelling' && state.available_actions?.includes('cancel')) appendLaneAction(actions, `\u53d6\u6d88\u7b2c ${round} \u8f6e`, 'cancel-round', source.id, trigger => showCancelDialog(trigger.currentTarget, lane, state, () => laneCommand(draft, lane, state, 'cancel')), true);
    if (!readOnly && !refreshOnly && !pending && state.status === 'interrupted') appendLaneAction(actions, `\u6062\u590d\u7b2c ${round} \u8f6e`, 'resume-round', source.id, () => laneCommand(draft, lane, state, 'resume'));
    else if (!readOnly && !refreshOnly && !pending && state.available_actions?.includes('retry')) appendLaneAction(actions, `\u91cd\u8bd5\u7b2c ${round} \u8f6e`, 'retry-round', source.id, () => laneCommand(draft, lane, state, 'retry'));
    else if (!readOnly && !refreshOnly && !busy && !pending && state.available_actions?.includes('start') && lane.adapter.execution_eligible !== false) appendLaneAction(actions, `\u8fd0\u884c\u7b2c ${round} \u8f6e`, 'start-round', source.id, () => startLaneRound(draft, lane, state));
    if (!readOnly && !refreshOnly && !busy && !pending && state.status === 'succeeded' && completedRound > 0 && lane.adapter.execution_eligible !== false) {
        const targetRound = completedRound;
        const predecessor = checkpoints.find(checkpoint => checkpoint.round_position === targetRound - 1 && checkpoint.publish_state === 'ready') || null;
        appendLaneAction(actions, `\u91cd\u6784\u5f53\u524d\u7b2c ${targetRound} \u8f6e`, 'rebuild-current-round', source.id, trigger => showRebuildDialog(
            trigger.currentTarget, lane, targetRound, predecessor,
            () => rebuildLaneRound(draft, lane, state, targetRound, predecessor),
        ));
    }
    if (!readOnly && pending) { const pendingText = document.createElement('p'); pendingText.className = 'lane-pending'; pendingText.textContent = state.status === 'running' ? `\u6b63\u5728\u7ec8\u6b62\u7b2c ${round} \u8f6e\u7684\u5b8c\u6574\u8fdb\u7a0b\u6811\u2026` : `\u6b63\u5728\u542f\u52a8\u7b2c ${round} \u8f6e\u2026`; actions.appendChild(pendingText); }
    card.appendChild(actions);
    let conversation;
    const selectConversationAttempt = attemptId => {
        draftState.laneConversationAttemptById = {...draftState.laneConversationAttemptById, [lane.id]: attemptId};
        if (!conversation) return;
        conversation.querySelectorAll('[data-ui="conversation-round-jump"]').forEach(button => {
            button.setAttribute('aria-current', String(button.dataset.conversationAttempt === attemptId));
        });
        const orderedAttempts = [...attempts].sort((left, right) => (
            (Number(left.round_position) || 0) - (Number(right.round_position) || 0)
            || (Number(left.attempt_ordinal) || 0) - (Number(right.attempt_ordinal) || 0)
        ));
        const selectedIndex = orderedAttempts.findIndex(attempt => attempt.id === attemptId);
        const previous = conversation.querySelector('[data-ui="conversation-previous"]');
        const next = conversation.querySelector('[data-ui="conversation-next"]');
        if (previous) previous.disabled = selectedIndex <= 0;
        if (next) next.disabled = selectedIndex < 0 || selectedIndex >= orderedAttempts.length - 1;
        card.querySelectorAll('[data-ui="view-build-conversation"]').forEach(button => {
            button.setAttribute('aria-pressed', String(button.dataset.conversationAttempt === attemptId));
        });
        const target = [...conversation.querySelectorAll('[data-ui="conversation-round-start"]')]
            .find(item => item.dataset.conversationAttempt === attemptId);
        target?.scrollIntoView({behavior: 'smooth', block: 'start'});
    };
    conversation = renderBuildSessionConversation(
        sourceDraft, lane, attempts, checkpoints, round, selectedAttemptId, selectConversationAttempt,
    );
    card.appendChild(conversation);
    // Attempts and checkpoints are short lists that read as a pair; side by side they cost one screen
    // section instead of two.
    const columns = document.createElement('div'); columns.className = 'lane-card-columns'; card.appendChild(columns);
    const ledgerColumn = document.createElement('section'); ledgerColumn.className = 'lane-card-column'; columns.appendChild(ledgerColumn);
    const ledgerTitle = document.createElement('h4'); ledgerTitle.textContent = '\u5c1d\u8bd5\u8bb0\u5f55'; ledgerColumn.appendChild(ledgerTitle);
    const ledger = document.createElement('ol'); ledger.className = 'lane-attempt-ledger';
    if (!attempts.length) { const empty = document.createElement('li'); empty.dataset.ui = 'empty-attempts'; empty.textContent = '\u5c1a\u672a\u8fd0\u884c\u4efb\u4f55\u8f6e\u6b21\uff1b\u4ece\u7b2c 1 \u8f6e\u5f00\u59cb\u3002'; ledger.appendChild(empty); }
    attempts.forEach((attempt, index) => {
        const item = document.createElement('li'); item.dataset.attempt = attempt.id; item.dataset.round = String(attempt.round_position || round);
        const time = attempt.finished_at || attempt.started_at || attempt.created_at || '';
        const label = document.createElement('span'); label.textContent = `Attempt ${attempt.attempt_ordinal || attempts.length - index}\uff1a${chineseLaneStatus(attempt.status, attempt.round_position || round)}${time ? ` \u00b7 ${time}` : ''}${attempt.terminal_reason ? ` \u00b7 ${attempt.terminal_reason}` : ''}`;
        const view = document.createElement('button'); view.type = 'button'; view.dataset.ui = 'view-build-conversation'; view.dataset.conversationAttempt = attempt.id; view.textContent = `\u67e5\u770b\u7b2c ${attempt.round_position || round} \u8f6e\u5bf9\u8bdd`;
        view.setAttribute('aria-pressed', String(selectedAttemptId === attempt.id));
        view.addEventListener('click', () => selectConversationAttempt(attempt.id));
        item.append(label, view); ledger.appendChild(item);
    }); ledgerColumn.appendChild(ledger);
    const checkpointColumn = document.createElement('section'); checkpointColumn.className = 'lane-card-column'; columns.appendChild(checkpointColumn);
    const checkpointTitle = document.createElement('h4'); checkpointTitle.textContent = 'Checkpoint'; checkpointColumn.appendChild(checkpointTitle);
    const checkpointList = document.createElement('ol'); checkpointList.className = 'checkpoint-list';
    if (!checkpoints.length) { const empty = document.createElement('li'); empty.textContent = '\u5c1a\u65e0\u53ef\u9884\u89c8\u7684 Checkpoint\u3002'; checkpointList.appendChild(empty); }
    checkpoints.forEach(checkpoint => {
        const item = document.createElement('li'); item.className = 'checkpoint-card'; item.dataset.ui = checkpoint.publish_state === 'ready' ? 'checkpoint-card' : 'checkpoint-invalid'; item.dataset.lane = lane.id; item.dataset.round = String(checkpoint.round_position || round); item.dataset.checkpoint = checkpoint.id;
        const cpRound = checkpoint.round_position || round; const checkpointName = document.createElement('strong'); checkpointName.textContent = `cp${cpRound} \u00b7 ${checkpoint.publish_state === 'ready' ? '\u5df2\u53d1\u5e03' : '\u65e0\u6cd5\u9a8c\u8bc1'}`; item.appendChild(checkpointName);
        const metadata = document.createElement('p'); metadata.textContent = `SHA-256 ${shortHash(checkpoint.artifact_sha256)} \u00b7 ${checkpoint.file_count ?? 0} \u4e2a\u6587\u4ef6 \u00b7 ${checkpoint.entry_path || 'index.html'}`; metadata.title = `prompt SHA-256: ${checkpoint.prompt_sha256 || ''}\nartifact SHA-256: ${checkpoint.artifact_sha256 || ''}`; item.appendChild(metadata);
        const canPreview = checkpoint.publish_state === 'ready' && checkpoint.preview_url && previewUrlMatchesCheckpoint(checkpoint.preview_url, checkpoint);
        if (canPreview) {
            const previewActions = document.createElement('div'); previewActions.className = 'checkpoint-actions';
            appendLaneAction(previewActions, `\u52a0\u8f7d cp${cpRound} \u9884\u89c8`, 'load-preview', source.id, () => mountCheckpointPreview(item, lane, checkpoint, checkpoint.preview_url));
            if (!readOnly && !refreshOnly && !busy && !pending && cpRound < total && lane.adapter.execution_eligible !== false) appendLaneAction(previewActions, `\u57fa\u4e8e cp${cpRound} \u6784\u5efa\u7b2c ${cpRound + 1} \u8f6e`, 'build-from-checkpoint', source.id, trigger => showRebuildDialog(
                trigger.currentTarget, lane, cpRound + 1, checkpoint,
                () => rebuildLaneRound(draft, lane, state, cpRound + 1, checkpoint),
            ));
            const open = document.createElement('a'); open.href = checkpoint.preview_url; open.target = '_blank'; open.rel = 'noopener'; open.textContent = `\u5728\u65b0\u6807\u7b7e\u9875\u6253\u5f00 cp${cpRound}`; open.className = 'preview-open'; previewActions.appendChild(open); item.appendChild(previewActions);
        } else if (checkpoint.publish_state !== 'ready') { const invalid = document.createElement('p'); invalid.textContent = 'Checkpoint \u65e0\u6cd5\u9a8c\u8bc1\uff1b\u672a\u63d0\u4f9b\u9884\u89c8\u3002'; item.appendChild(invalid); }
        checkpointList.appendChild(item);
    }); checkpointColumn.appendChild(checkpointList);
    return card;
}

function mountCheckpointPreview(checkpointCard, lane, checkpoint, url) {
    if (!previewUrlMatchesCheckpoint(url, checkpoint)) return;
    checkpointCard.closest('.execution-lane-card')?.querySelectorAll('.checkpoint-preview').forEach(item => item.remove());
    const preview = document.createElement('section'); preview.className = 'checkpoint-preview';
    const identity = document.createElement('p'); identity.textContent = `\u9884\u89c8\uff1a${lane.label} \u00b7 cp${checkpoint.round_position} \u00b7 ${shortHash(checkpoint.artifact_sha256)}`;
    const frame = document.createElement('iframe'); frame.title = `${lane.label} cp${checkpoint.round_position} \u9884\u89c8`; frame.loading = 'lazy'; frame.setAttribute('sandbox', 'allow-scripts allow-pointer-lock'); frame.src = url;
    const overlay = document.createElement('button'); overlay.type = 'button'; overlay.className = 'iframe-overlay'; overlay.textContent = '\u70b9\u51fb\u540e\u805a\u7126\u6e38\u620f\u4ee5\u4f7f\u7528\u952e\u76d8\u8f93\u5165'; overlay.addEventListener('click', () => { frame.focus(); overlay.remove(); });
    preview.append(identity, frame, overlay); checkpointCard.appendChild(preview);
}

function harnessBuildEntries() {
    const entries = draftState.laneHistory.flatMap(record => record.laneSet.lanes.map(lane => ({
        lane, laneSet: record.laneSet, execution: record.execution, readOnly: true,
        createdAt: lane.created_at || record.laneSet.created_at || '',
    })));
    if (draftState.laneSet) draftState.laneSet.lanes.forEach(lane => entries.push({
        lane, laneSet: draftState.laneSet, execution: draftState.laneExecution, readOnly: false,
        createdAt: lane.created_at || draftState.laneSet.created_at || '',
    }));
    return entries.sort((left, right) => left.createdAt.localeCompare(right.createdAt) || left.lane.ordinal - right.lane.ordinal)
        .map((entry, index) => ({...entry, buildNumber: index + 1}));
}

function renderHarnessBuildItem(draft, entry) {
    const state = laneStateFor(entry.lane, entry.execution);
    const checkpoints = Array.isArray(state.checkpoints) ? state.checkpoints : [];
    const item = document.createElement('details'); item.className = 'harness-build-item'; item.dataset.ui = 'harness-build-item'; item.dataset.lane = entry.lane.id;
    item.open = Object.hasOwn(draftState.laneBuildExpandedById, entry.lane.id)
        ? Boolean(draftState.laneBuildExpandedById[entry.lane.id])
        : !entry.readOnly;
    item.addEventListener('toggle', () => { draftState.laneBuildExpandedById[entry.lane.id] = item.open; });
    const summary = document.createElement('summary'); summary.className = 'harness-build-item-summary'; summary.dataset.ui = 'harness-build-item-summary';
    const identity = document.createElement('span'); identity.className = 'harness-build-item-identity'; identity.textContent = `Harness Build ${entry.buildNumber} · ${entry.lane.adapter.display_name || entry.lane.adapter.id}`;
    const status = document.createElement('span'); status.className = `lane-state-chip state-${entry.readOnly ? 'history' : state.status}`;
    status.textContent = entry.readOnly ? `历史记录 · ${checkpoints.length} 个 Checkpoint` : chineseLaneStatus(state.status, laneStatusRound(state));
    const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'destructive harness-build-delete'; remove.dataset.ui = 'delete-harness-build'; remove.textContent = '删除 Build'; remove.disabled = Boolean(draftState.lanePendingById[entry.lane.id]);
    remove.addEventListener('click', event => {
        event.preventDefault(); event.stopPropagation();
        showDeleteHarnessBuildDialog(remove, entry, () => deleteHarnessBuild(draft, entry));
    });
    summary.append(identity, status, remove); item.append(summary, renderExecutionLaneCard(draft, entry.lane, entry));
    return item;
}

function renderExecutionLanes(draft) {
    const section = document.createElement('section'); section.className = 'execution-lanes';
    harnessBuildEntries().forEach(entry => section.appendChild(renderHarnessBuildItem(draft, entry)));
    return section;
}

function showDeleteHarnessBuildDialog(returnFocus, entry, confirm) {
    const host = document.createElement('div'); host.className = 'draft-dialog-backdrop';
    const dialog = document.createElement('section'); dialog.className = 'draft-dialog'; dialog.dataset.ui = 'delete-harness-build-dialog'; dialog.setAttribute('role', 'dialog'); dialog.setAttribute('aria-modal', 'true');
    const title = document.createElement('h3'); title.id = 'delete-harness-build-title'; title.textContent = `删除 Harness Build ${entry.buildNumber}？`;
    const body = document.createElement('p'); body.id = 'delete-harness-build-body'; body.textContent = '该 Build 的 Workspace、Attempt、Checkpoint 都会被删除；其他 Build 与题目不会受影响。此操作无法撤销。';
    dialog.setAttribute('aria-labelledby', title.id); dialog.setAttribute('aria-describedby', body.id);
    const close = document.createElement('button'); close.type = 'button'; close.textContent = '取消';
    const confirmButton = document.createElement('button'); confirmButton.type = 'button'; confirmButton.className = 'destructive'; confirmButton.textContent = '确认删除 Build';
    const dismiss = () => { host.remove(); returnFocus?.focus(); };
    close.addEventListener('click', dismiss); confirmButton.addEventListener('click', async () => { confirmButton.disabled = true; await confirm(); dismiss(); });
    dialog.addEventListener('keydown', event => {
        if (event.key === 'Escape') { event.preventDefault(); dismiss(); return; }
        if (event.key === 'Tab') { event.preventDefault(); (document.activeElement === close ? confirmButton : close).focus(); }
    });
    dialog.append(title, body, close, confirmButton); host.appendChild(dialog); document.body.appendChild(host); close.focus();
}

async function deleteHarnessBuild(draft, entry) {
    if (draftState.lanePendingById[entry.lane.id]) return;
    draftState.lanePendingById[entry.lane.id] = true;
    draftState.laneStatus = `正在删除 Harness Build ${entry.buildNumber}…`;
    renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(entry.laneSet.id)}/lanes/${encodeURIComponent(entry.lane.id)}`, {method: 'DELETE'});
        if (!response.ok) {
            const payload = await response.json().catch(() => ({}));
            const code = payload?.detail?.code;
            if (code === 'harness_build_active') throw new Error('active');
            if (code === 'harness_build_exported') throw new Error('exported');
            throw new Error('delete failed');
        }
        if (entry.laneSet.id === draftState.laneSet?.id) localStorage.removeItem(laneStorageKey(draft));
        await enterLaneMode();
    } catch (error) {
        delete draftState.lanePendingById[entry.lane.id];
        draftState.laneBuildExpandedById[entry.lane.id] = true;
        draftState.laneStatus = error.message === 'active'
            ? '该 Build 正在运行；请先取消当前轮次，再删除。'
            : error.message === 'exported'
            ? '该 Build 已用于冻结导出，为保留不可变来源，不能删除。'
            : '删除 Build 失败；现有 Build 与 Checkpoint 未被修改。';
        renderLaneWorkspace();
    }
}

function showCancelDialog(returnFocus, lane, state, confirm) {
    const host = document.createElement('div'); host.className = 'draft-dialog-backdrop';
    const dialog = document.createElement('section'); dialog.className = 'draft-dialog'; dialog.dataset.ui = 'cancel-dialog'; dialog.setAttribute('role', 'dialog'); dialog.setAttribute('aria-modal', 'true');
    const round = state.next_round_position || state.attempts?.[0]?.round_position || 1;
    const title = document.createElement('h3'); title.id = 'cancel-dialog-title'; title.textContent = `\u53d6\u6d88\u7b2c ${round} \u8f6e\uff1f`;
    const body = document.createElement('p'); body.id = 'cancel-dialog-body'; body.textContent = `\u8fd9\u4f1a\u7ec8\u6b62 ${lane.label} \u5f53\u524d Attempt \u7684\u5b8c\u6574\u8fdb\u7a0b\u6811\u3002\u672a\u5b8c\u6210\u6587\u4ef6\u4e0d\u4f1a\u6210\u4e3a Checkpoint\uff0c\u5df2\u6709 Attempt \u548c Checkpoint \u4f1a\u4fdd\u7559\u3002`;
    dialog.setAttribute('aria-labelledby', title.id); dialog.setAttribute('aria-describedby', body.id);
    const close = document.createElement('button'); close.type = 'button'; close.textContent = '\u5173\u95ed';
    const confirmButton = document.createElement('button'); confirmButton.type = 'button'; confirmButton.className = 'destructive'; confirmButton.textContent = `\u786e\u8ba4\u53d6\u6d88\u7b2c ${round} \u8f6e`;
    const dismiss = () => { host.remove(); returnFocus?.focus(); };
    close.addEventListener('click', dismiss); confirmButton.addEventListener('click', async () => { confirmButton.disabled = true; await confirm(); dismiss(); });
    dialog.addEventListener('keydown', event => {
        if (event.key === 'Escape') { event.preventDefault(); dismiss(); return; }
        if (event.key === 'Tab') { event.preventDefault(); (document.activeElement === close ? confirmButton : close).focus(); }
    });
    dialog.append(title, body, close, confirmButton); host.appendChild(dialog); document.body.appendChild(host); close.focus();
}

function showRebuildDialog(returnFocus, lane, roundPosition, predecessor, confirm) {
    const host = document.createElement('div'); host.className = 'draft-dialog-backdrop';
    const dialog = document.createElement('section'); dialog.className = 'draft-dialog'; dialog.dataset.ui = 'rebuild-dialog'; dialog.setAttribute('role', 'dialog'); dialog.setAttribute('aria-modal', 'true');
    const title = document.createElement('h3'); title.id = 'rebuild-dialog-title'; title.textContent = `\u91cd\u65b0\u6784\u5efa\u7b2c ${roundPosition} \u8f6e\uff1f`;
    const base = predecessor ? `cp${predecessor.round_position}` : '\u521d\u59cb\u5de5\u4f5c\u533a';
    const body = document.createElement('p'); body.id = 'rebuild-dialog-body'; body.textContent = `\u5c06\u4ece${base}\u542f\u52a8\u65b0 Attempt\u3002\u7b2c ${roundPosition} \u8f6e\u53ca\u4e4b\u540e\u7684 Checkpoint \u4f1a\u5931\u6548\uff1b\u65e7 Attempt \u4e0e Build conversation \u4ecd\u4fdd\u7559\u53ef\u67e5\u3002`;
    dialog.setAttribute('aria-labelledby', title.id); dialog.setAttribute('aria-describedby', body.id);
    const close = document.createElement('button'); close.type = 'button'; close.textContent = '\u5173\u95ed';
    const confirmButton = document.createElement('button'); confirmButton.type = 'button'; confirmButton.className = 'destructive'; confirmButton.textContent = `\u786e\u8ba4\u91cd\u6784\u7b2c ${roundPosition} \u8f6e`;
    const dismiss = () => { host.remove(); returnFocus?.focus(); };
    close.addEventListener('click', dismiss); confirmButton.addEventListener('click', async () => { confirmButton.disabled = true; await confirm(); dismiss(); });
    dialog.addEventListener('keydown', event => {
        if (event.key === 'Escape') { event.preventDefault(); dismiss(); return; }
        if (event.key === 'Tab') { event.preventDefault(); (document.activeElement === close ? confirmButton : close).focus(); }
    });
    dialog.append(title, body, close, confirmButton); host.appendChild(dialog); document.body.appendChild(host); close.focus();
}

function exportText(parent, tag, text, className = '') {
    const node = document.createElement(tag); if (className) node.className = className; node.textContent = text; parent.appendChild(node); return node;
}

function laneAdapterIsolationGap(adapter) {
    if (adapter.kind !== 'custom' || adapter.eligible) return '';
    const missing = Object.entries(adapter.isolation_controls || {}).filter(([, state]) => state !== 'enforced').map(([control]) => control);
    return missing.length ? `\u7f3a\u5c11\u9694\u79bb\u63a7\u5236\uff1a${missing.join(', ')}` : '\u5b89\u5168\u72b6\u6001\u672a\u77e5\uff0c\u65e0\u6cd5\u542f\u7528\u81ea\u5b9a\u4e49\u9002\u914d\u5668\u3002';
}

// Registered local CLIs run as the current OS user, so keep that execution boundary visible.
function laneAdapterTrustNotice(adapter) {
    if (adapter.kind !== 'local_trusted' || !adapter.eligible) return null;
    const safety = document.createElement('span'); safety.className = 'lane-adapter-trust'; safety.dataset.ui = 'adapter-trust-notice';
    safety.textContent = '\u672c\u673a CLI \u4f1a\u4ee5\u5f53\u524d Windows \u7528\u6237\u8eab\u4efd\u8fd0\u884c\u3002';
    return safety;
}

function laneAdapterUnavailableReason(adapter) {
    if (adapter.checked === false || adapter.reason === 'not_checked') return '\u9009\u62e9\u540e\u68c0\u6d4b';
    const reasons = {
        version_probe_failed: '\u672a\u627e\u5230 Harness \u547d\u4ee4\uff0c\u6216\u7248\u672c\u68c0\u6d4b\u547d\u4ee4\u6267\u884c\u5931\u8d25',
        version_probe_timeout: '\u7248\u672c\u68c0\u6d4b\u8d85\u65f6',
        version_probe_output_limited: '\u7248\u672c\u68c0\u6d4b\u8f93\u51fa\u8d85\u8fc7\u9650\u5236',
        isolation_unknown: '\u81ea\u5b9a\u4e49 Harness \u7684\u9694\u79bb\u8bc1\u636e\u4e0d\u5b8c\u6574',
    };
    if (adapter.reason === 'authentication_required') {
        return adapter.id?.startsWith('cursor-backend+')
            ? '\u9700\u8981\u4e3a Arena \u670d\u52a1\u914d\u7f6e CURSOR_API_KEY'
            : '\u5df2\u5b89\u88c5\uff0c\u4f46\u5c1a\u672a\u767b\u5f55\u6216\u51ed\u636e\u65e0\u6548';
    }
    return reasons[adapter.reason] || adapter.reason;
}

function laneAdapterChecked(adapter) {
    return adapter?.checked !== false && adapter?.reason !== 'not_checked';
}

function laneAdapterSelectable(adapter) {
    return Boolean(adapter?.eligible || !laneAdapterChecked(adapter));
}

function laneAdapterIdentity(adapter) {
    if (draftState.laneAdapterCheckingId === adapter.id) return `${adapter.id} \u00b7 \u6b63\u5728\u68c0\u6d4b\u2026`;
    const reason = laneAdapterUnavailableReason(adapter);
    return `${adapter.id} \u00b7 ${adapter.version || reason || '\u4e0d\u53ef\u7528'}${adapter.version && reason ? ` \u00b7 ${reason}` : ''}`;
}

async function probeLaneAdapter(adapterId, focusSelector = '') {
    const draft = draftState.active;
    const adapter = draftState.laneAdapters.find(item => item.id === adapterId);
    if (!draft || !adapter || draftState.laneAdapterCheckingId) return;
    const laneSequence = draftState.laneSequence;
    const probeSequence = ++draftState.laneAdapterProbeSequence;
    draftState.laneAdapterCheckingId = adapterId;
    draftState.laneStatus = `\u6b63\u5728\u68c0\u6d4b ${adapter.display_name || adapter.id}\u2026`;
    renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/adapters/${encodeURIComponent(adapterId)}?revision=${encodeURIComponent(draft.revision)}`);
        if (!response.ok) throw new Error('adapter probe failed');
        const checked = await response.json();
        if (probeSequence !== draftState.laneAdapterProbeSequence || !laneOperationIsCurrent(laneSequence, draft)) return;
        draftState.laneAdapters = draftState.laneAdapters.map(item => item.id === adapterId ? checked : item);
        const reason = laneAdapterUnavailableReason(checked);
        draftState.laneStatus = checked.eligible
            ? `${checked.display_name || checked.id} \u68c0\u6d4b\u901a\u8fc7\u3002`
            : `${checked.display_name || checked.id} \u4e0d\u53ef\u7528\uff1a${reason || '\u5f53\u524d\u4e0d\u53ef\u6267\u884c'}\u3002`;
    } catch (_) {
        if (probeSequence === draftState.laneAdapterProbeSequence && laneOperationIsCurrent(laneSequence, draft)) {
            draftState.laneStatus = `\u65e0\u6cd5\u68c0\u6d4b ${adapter.display_name || adapter.id}\uff1b\u672a\u521b\u5efa\u4efb\u4f55 Build\u3002`;
        }
    } finally {
        if (probeSequence === draftState.laneAdapterProbeSequence && laneOperationIsCurrent(laneSequence, draft)) {
            draftState.laneAdapterCheckingId = '';
            renderLaneWorkspace();
            if (focusSelector) queueMicrotask(() => document.querySelector(focusSelector)?.focus());
        }
    }
}

function selectLaneAdapter(adapterId, focusSelector) {
    draftState.laneSelection = adapterId ? [adapterId] : [];
    const adapter = draftState.laneAdapters.find(item => item.id === adapterId);
    if (adapter && !laneAdapterChecked(adapter)) probeLaneAdapter(adapter.id, focusSelector);
    else {
        renderLaneWorkspace();
        if (focusSelector) document.querySelector(focusSelector)?.focus();
    }
}

// The option label carries the same provenance the card used to show, so an unavailable harness
// cannot look ready and the picked adapter's identity is legible without opening a disclosure.
function laneAdapterOptionText(adapter) {
    const gap = laneAdapterIsolationGap(adapter);
    return `${adapter.display_name} \u00b7 ${laneAdapterIdentity(adapter)}${gap ? ` \u00b7 ${gap}` : ''}`;
}

function laneAdapterOptionGroup(label, adapters, decorate) {
    if (!adapters.length) return null;
    const group = document.createElement('optgroup'); group.label = label;
    adapters.forEach(adapter => {
        const option = document.createElement('option'); option.value = adapter.id; option.textContent = laneAdapterOptionText(adapter);
        decorate(option, adapter); group.appendChild(option);
    });
    return group;
}

function renderLaneAdapterDetail(adapter) {
    const detail = document.createElement('div'); detail.className = 'lane-adapter-picked';
    const name = document.createElement('strong'); name.textContent = adapter.display_name;
    const identity = document.createElement('span'); identity.className = 'lane-adapter-detail'; identity.id = `adapter-reason-${adapter.id}`; identity.textContent = laneAdapterIdentity(adapter);
    detail.append(name, identity);
    const trust = laneAdapterTrustNotice(adapter); if (trust) detail.appendChild(trust);
    const disclosure = document.createElement('details'); const summary = document.createElement('summary'); summary.textContent = '\u7ed3\u6784\u5316\u9002\u914d\u5668\u914d\u7f6e'; disclosure.appendChild(summary);
    [['name', adapter.display_name], ['id', adapter.id], ['version', adapter.version || '\u672a\u77e5'], ['capabilities', Object.keys(adapter.capabilities || {}).join(', ') || '\u65e0']].forEach(([title, value]) => { const row = document.createElement('p'); row.textContent = `${title}: ${value}`; disclosure.appendChild(row); });
    detail.appendChild(disclosure); return detail;
}

function renderLaneAdapterSetupGuide(adapter) {
    const guide = adapter?.setup;
    if (!guide) return null;
    const card = document.createElement('section'); card.className = 'lane-adapter-setup'; card.dataset.ui = 'adapter-setup-guide';
    const heading = document.createElement('strong'); heading.textContent = `\u5982\u4f55\u914d\u7f6e ${guide.harness_label || laneAdapterConfiguration(adapter).harnessLabel}`; card.appendChild(heading);
    const diagnostic = document.createElement('p'); diagnostic.className = adapter.eligible ? 'lane-adapter-setup-ready' : 'lane-adapter-setup-warning';
    diagnostic.textContent = adapter.eligible
        ? `\u5f53\u524d\u72b6\u6001\uff1a\u68c0\u6d4b\u901a\u8fc7\uff08${adapter.version || '\u7248\u672c\u672a\u77e5'}\uff09`
        : `\u5f53\u524d\u72b6\u6001\uff1a${laneAdapterUnavailableReason(adapter) || '\u5f53\u524d\u4e0d\u53ef\u6267\u884c'}`;
    card.appendChild(diagnostic);
    const appendCommands = (title, commands, ui) => {
        if (!commands?.length) return;
        const label = document.createElement('span'); label.className = 'lane-adapter-setup-label'; label.textContent = title; card.appendChild(label);
        commands.forEach(command => { const code = document.createElement('code'); code.dataset.ui = ui; code.textContent = command; card.appendChild(code); });
    };
    const appendSteps = (title, steps, className = '') => {
        if (!steps?.length) return;
        const label = document.createElement('span'); label.className = 'lane-adapter-setup-label'; label.textContent = title; card.appendChild(label);
        const list = document.createElement('ol'); if (className) list.className = className;
        steps.forEach(step => { const item = document.createElement('li'); item.textContent = step; list.appendChild(item); });
        card.appendChild(list);
    };
    appendCommands('\u5b89\u88c5', guide.install_commands, 'adapter-install-command');
    appendSteps('\u767b\u5f55 / \u914d\u7f6e', guide.configuration_steps);
    appendCommands('\u9a8c\u8bc1', guide.verification_commands, 'adapter-verify-command');
    if (guide.notes?.length) appendSteps('\u6ce8\u610f', guide.notes, 'lane-adapter-setup-notes');
    if (guide.docs_url) {
        const link = document.createElement('a'); link.href = guide.docs_url; link.target = '_blank'; link.rel = 'noopener noreferrer'; link.textContent = '\u6253\u5f00\u5b98\u65b9\u914d\u7f6e\u6587\u6863'; card.appendChild(link);
    }
    return card;
}

function laneAdapterConfiguration(adapter) {
    const id = String(adapter?.id || '');
    const displayName = String(adapter?.display_name || id);
    const idSeparator = id.indexOf('+');
    const displayParts = displayName.split(/\s+\+\s+/);
    if (idSeparator > 0) {
        return {
            harnessId: id.slice(0, idSeparator),
            harnessLabel: displayParts.length > 1 ? displayParts[0] : id.slice(0, idSeparator),
            modelLabel: displayParts.length > 1 ? displayParts.slice(1).join(' + ') : id.slice(idSeparator + 1),
        };
    }
    if (adapterIsCodex(adapter)) {
        return {
            harnessId: 'codex',
            harnessLabel: 'Codex',
            modelLabel: displayName.replace(/^Codex(?:\s+\+)?\s*/i, '') || '\u9ed8\u8ba4\u6a21\u578b',
        };
    }
    return {harnessId: id, harnessLabel: displayName, modelLabel: '\u9ed8\u8ba4\u6a21\u578b'};
}

const TERMINAL_DRAFT_BATCH_STATES = new Set(['completed', 'partial', 'failed', 'cancelled']);
const DRAFT_BATCH_STATUS_LABELS = {
    queued: '排队中', preparing: '准备中', running: '运行中', completed: '已完成',
    partial: '部分完成', failed: '失败', cancelled: '已停止', skipped: '已跳过',
};

function draftBatchOperationIsCurrent(draft) {
    return Boolean(draft && draftState.laneMode && draftState.active?.id === draft.id
        && draftState.active?.revision === draft.revision
        && draftState.laneTargetId === draft.id && draftState.laneTargetRevision === draft.revision);
}

function draftBatchIsActive() {
    return Boolean(draftState.laneBatch && !TERMINAL_DRAFT_BATCH_STATES.has(draftState.laneBatch.status));
}

function stopDraftBatchUpdates() {
    if (draftState.laneBatchPollTimer !== null) clearTimeout(draftState.laneBatchPollTimer);
    draftState.laneBatchPollTimer = null;
}

function scheduleDraftBatchPoll(draft, batchId = draftState.laneBatch?.id) {
    stopDraftBatchUpdates();
    if (!batchId || !draftBatchOperationIsCurrent(draft) || TERMINAL_DRAFT_BATCH_STATES.has(draftState.laneBatch?.status)) return;
    draftState.laneBatchPollTimer = setTimeout(() => {
        draftState.laneBatchPollTimer = null;
        loadDraftBatch(batchId, draft);
    }, 1500);
}

function draftBatchSelectedAdapters() {
    return draftState.laneBatchAdapterIds
        .map(id => draftState.laneAdapters.find(adapter => adapter.id === id && adapter.eligible))
        .filter(Boolean);
}

function draftBatchHasCapacity(adapterIds = draftState.laneBatchAdapterIds) {
    const existing = (draftState.laneSet?.lanes || []).map(lane => lane.adapter.id);
    return new Set([...existing, ...adapterIds]).size <= MAX_HARNESS_BUILDS_PER_LANE_SET;
}

function draftBatchHarnessGroups() {
    const groups = new Map();
    draftState.laneAdapters.forEach(adapter => {
        const configuration = laneAdapterConfiguration(adapter);
        if (!groups.has(configuration.harnessId)) groups.set(configuration.harnessId, {
            id: configuration.harnessId,
            label: configuration.harnessLabel,
            adapters: [],
        });
        groups.get(configuration.harnessId).adapters.push(adapter);
    });
    return [...groups.values()];
}

async function draftBatchSetHarnessSelection(group, checked) {
    const existing = draftState.laneBatchAdapterIds.filter(id => !group.adapters.some(adapter => adapter.id === id));
    if (!checked) {
        draftState.laneBatchAdapterIds = existing;
        draftState.laneBatchError = '';
        renderLaneWorkspace();
        return;
    }
    let preferred = group.adapters.find(adapter => adapter.id === draftState.laneBatchModelByHarness[group.id] && laneAdapterSelectable(adapter))
        || group.adapters.find(laneAdapterSelectable);
    if (!preferred) return;
    draftState.laneBatchModelByHarness[group.id] = preferred.id;
    if (!laneAdapterChecked(preferred)) {
        await probeLaneAdapter(preferred.id);
        preferred = group.adapters.map(adapter => draftState.laneAdapters.find(item => item.id === adapter.id) || adapter)
            .find(adapter => adapter.id === preferred.id);
        if (!preferred?.eligible) return;
    }
    const next = [...existing, preferred.id];
    if (!draftBatchHasCapacity(next)) {
        draftState.laneBatchError = `当前任务最多保留 ${MAX_HARNESS_BUILDS_PER_LANE_SET} 个 Harness Build。`;
        renderLaneWorkspace();
        return;
    }
    draftState.laneBatchAdapterIds = next;
    draftState.laneBatchError = '';
    renderLaneWorkspace();
}

async function draftBatchSetModel(group, adapterId) {
    draftState.laneBatchModelByHarness[group.id] = adapterId;
    const selected = draftState.laneBatchAdapterIds.some(id => group.adapters.some(adapter => adapter.id === id));
    if (!selected) return;
    let adapter = draftState.laneAdapters.find(item => item.id === adapterId);
    if (!laneAdapterChecked(adapter)) {
        await probeLaneAdapter(adapterId);
        adapter = draftState.laneAdapters.find(item => item.id === adapterId);
        if (!adapter?.eligible) return;
    }
    const next = [...draftState.laneBatchAdapterIds.filter(id => !group.adapters.some(item => item.id === id)), adapterId];
    if (!draftBatchHasCapacity(next)) {
        draftState.laneBatchError = `当前任务最多保留 ${MAX_HARNESS_BUILDS_PER_LANE_SET} 个 Harness Build。`;
        renderLaneWorkspace();
        return;
    }
    draftState.laneBatchAdapterIds = next;
    draftState.laneBatchError = '';
    renderLaneWorkspace();
}

async function draftBatchAddPickedAdapter(adapterId) {
    const adapter = draftState.laneAdapters.find(item => item.id === adapterId);
    if (!adapter) return;
    const configuration = laneAdapterConfiguration(adapter);
    const group = draftBatchHarnessGroups().find(item => item.id === configuration.harnessId);
    if (!group) return;
    draftState.laneBatchModelByHarness[group.id] = adapter.id;
    await draftBatchSetHarnessSelection(group, true);
    if (draftState.laneBatchAdapterIds.includes(adapter.id)) {
        draftState.laneBatchPickerAdapterId = '';
        renderLaneWorkspace();
    }
}

async function refreshDraftBatchAdapters(draft = draftState.active) {
    if (!draft || draftState.laneAdapterCheckingId || draftState.laneBatchPending || draftBatchIsActive()) return;
    const sequence = draftState.laneSequence;
    draftState.laneAdapterCheckingId = '__all__';
    draftState.laneStatus = '正在重新检测全部 Harness…';
    renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/adapters?revision=${encodeURIComponent(draft.revision)}&refresh=true`);
        if (!response.ok) throw new Error('adapter refresh failed');
        const data = await response.json();
        if (!laneOperationIsCurrent(sequence, draft)) return;
        draftState.laneAdapters = data.adapters || [];
        const eligible = draftState.laneAdapters.filter(adapter => adapter.eligible).length;
        draftState.laneStatus = `Harness 检测完成：${eligible} 个配置可执行。`;
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) draftState.laneStatus = '无法刷新 Harness 状态；现有 Build 与 Checkpoint 未受影响。';
    } finally {
        if (laneOperationIsCurrent(sequence, draft)) {
            draftState.laneAdapterCheckingId = '';
            renderLaneWorkspace();
        }
    }
}

async function adoptDraftBatchLaneSet(batch, draft) {
    const laneSetId = batch?.targets?.find(target => target.lane_set_id)?.lane_set_id;
    if (!laneSetId || !draftBatchOperationIsCurrent(draft)) return;
    await reopenLaneSet(laneSetId, draftState.laneSequence, draft);
}

async function applyDraftBatch(batch, draft) {
    const valid = batch?.parser_adapter_id === '__existing_draft__'
        && Array.isArray(batch.targets) && batch.targets.length > 0
        && batch.targets.every(target => target.draft_id === draft.id && Number(target.source_fingerprint) === draft.revision);
    if (!valid) throw new Error('batch_mismatch');
    draftState.laneBatch = batch;
    draftState.laneBatchError = '';
    localStorage.setItem(draftBatchStorageKey(draft), batch.id);
    await adoptDraftBatchLaneSet(batch, draft);
    if (!draftBatchOperationIsCurrent(draft)) return;
    if (TERMINAL_DRAFT_BATCH_STATES.has(batch.status)) {
        stopDraftBatchUpdates();
        if (draftState.laneSet && batch.targets.some(target => target.lane_set_id === draftState.laneSet.id)) {
            await loadLaneExecution(draft, draftState.laneSequence);
        }
    } else {
        scheduleDraftBatchPoll(draft, batch.id);
    }
}

async function loadDraftBatch(batchId, draft = draftState.active) {
    if (!batchId || !draftBatchOperationIsCurrent(draft)) return;
    try {
        const response = await fetch(`${API}/api/drafts/batches/${encodeURIComponent(batchId)}`);
        if (response.status === 404) {
            localStorage.removeItem(draftBatchStorageKey(draft));
            draftState.laneBatch = null;
            draftState.laneBatchError = '';
            renderLaneWorkspace();
            return;
        }
        const payload = await response.json();
        if (!response.ok) throw new Error(payload?.detail?.code || 'batch_read_failed');
        await applyDraftBatch(payload, draft);
    } catch (error) {
        if (!draftBatchOperationIsCurrent(draft)) return;
        draftState.laneBatchError = error.message === 'batch_mismatch'
            ? '保存的批次不属于当前任务或修订版。'
            : '暂时无法读取批量构建进度；稍后会自动重试。';
        scheduleDraftBatchPoll(draft, batchId);
    }
    if (draftBatchOperationIsCurrent(draft)) renderLaneWorkspace();
}

async function recoverDraftBatch(draft) {
    const batchId = localStorage.getItem(draftBatchStorageKey(draft));
    if (batchId) await loadDraftBatch(batchId, draft);
}

async function startDraftBatch(draft = draftState.active) {
    const adapters = draftBatchSelectedAdapters();
    const throughRound = draftState.laneBatchThroughRound;
    if (!draft || draftState.laneBatchPending || draftBatchIsActive() || !adapters.length
        || !draftBatchHasCapacity() || (throughRound !== null && (throughRound < 1 || throughRound > draft.rounds.length))) return;
    draftState.laneBatchPending = true;
    draftState.laneBatchError = '';
    renderLaneWorkspace();
    try {
        const payload = {
            base_revision: draft.revision,
            target_adapter_ids: adapters.map(adapter => adapter.id),
            concurrency: adapters.length,
        };
        if (throughRound !== null) payload.through_round = throughRound;
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/batch-builds`, {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
        });
        const batch = await response.json();
        if (!response.ok) throw new Error(batch?.detail?.code || 'batch_start_failed');
        if (!draftBatchOperationIsCurrent(draft)) return;
        await applyDraftBatch(batch, draft);
    } catch (error) {
        if (draftBatchOperationIsCurrent(draft)) {
            const messages = {
                target_already_active: '所选 Harness 已在另一个批次中运行。',
                build_capacity: `当前任务最多保留 ${MAX_HARNESS_BUILDS_PER_LANE_SET} 个 Harness Build。`,
                stale_revision: '任务修订版已变化，请返回步骤 1 刷新后重试。',
                target_adapter_unavailable: '所选 Harness 当前不可执行，请刷新 Harness 状态。',
            };
            draftState.laneBatchError = messages[error.message] || '无法启动批量构建；已有 Build 与 Checkpoint 未被修改。';
        }
    } finally {
        if (draftBatchOperationIsCurrent(draft)) {
            draftState.laneBatchPending = false;
            renderLaneWorkspace();
        }
    }
}

async function cancelDraftBatch(draft = draftState.active) {
    if (!draft || draftState.laneBatchPending || !draftBatchIsActive()) return;
    draftState.laneBatchPending = true;
    draftState.laneBatchError = '';
    renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/batches/${encodeURIComponent(draftState.laneBatch.id)}/cancel`, {method: 'POST'});
        const batch = await response.json();
        if (!response.ok) throw new Error(batch?.detail?.code || 'batch_cancel_failed');
        if (draftBatchOperationIsCurrent(draft)) await applyDraftBatch(batch, draft);
    } catch (_) {
        if (draftBatchOperationIsCurrent(draft)) draftState.laneBatchError = '停止请求未送达；批次状态保持不变。';
    } finally {
        if (draftBatchOperationIsCurrent(draft)) {
            draftState.laneBatchPending = false;
            renderLaneWorkspace();
        }
    }
}

function renderDraftBatchProgress() {
    const batch = draftState.laneBatch;
    if (!batch) return null;
    const section = document.createElement('section'); section.className = 'authoring-batch-progress harness-batch-progress'; section.dataset.ui = 'draft-batch-progress';
    const head = document.createElement('div'); head.className = 'authoring-batch-progress-head';
    const heading = document.createElement('h4'); heading.textContent = `批次 ${batch.id.slice(0, 8)}`;
    const status = document.createElement('span'); status.className = `authoring-batch-status is-${batch.status}`; status.textContent = DRAFT_BATCH_STATUS_LABELS[batch.status] || batch.status;
    head.append(heading, status);
    if (!TERMINAL_DRAFT_BATCH_STATES.has(batch.status)) {
        const cancel = document.createElement('button'); cancel.type = 'button'; cancel.className = 'destructive'; cancel.textContent = '停止批次'; cancel.disabled = draftState.laneBatchPending; cancel.addEventListener('click', () => cancelDraftBatch()); head.appendChild(cancel);
    }
    section.appendChild(head);
    const wrap = document.createElement('div'); wrap.className = 'authoring-batch-table-wrap';
    const table = document.createElement('table');
    const tableHead = document.createElement('thead'); const headRow = document.createElement('tr');
    ['Harness / Model', '轮次', '状态'].forEach(label => { const cell = document.createElement('th'); cell.textContent = label; headRow.appendChild(cell); });
    tableHead.appendChild(headRow); table.appendChild(tableHead);
    const body = document.createElement('tbody');
    batch.targets.forEach(target => {
        const adapter = draftState.laneAdapters.find(item => item.id === target.adapter_id);
        const row = document.createElement('tr'); row.dataset.status = target.status;
        const adapterCell = document.createElement('td'); adapterCell.textContent = adapter?.display_name || target.adapter_id;
        const roundCell = document.createElement('td'); roundCell.textContent = `${target.current_round}/${target.total_rounds}`;
        const statusCell = document.createElement('td'); statusCell.textContent = `${DRAFT_BATCH_STATUS_LABELS[target.status] || target.status}${target.error_code ? ` · ${target.error_code}` : ''}`;
        row.append(adapterCell, roundCell, statusCell); body.appendChild(row);
    });
    table.appendChild(body); wrap.appendChild(table); section.appendChild(wrap);
    return section;
}

function renderHarnessBatchBuilder(draft) {
    const selected = draftBatchSelectedAdapters();
    const effectiveRound = draftState.laneBatchThroughRound ?? draft.rounds.length;
    const busy = draftState.laneBatchPending || draftBatchIsActive() || Boolean(draftState.laneAdapterCheckingId);
    const section = document.createElement('section'); section.className = 'harness-batch-builder'; section.dataset.ui = 'harness-batch-builder';
    const heading = document.createElement('div'); heading.className = 'harness-batch-heading';
    const copy = document.createElement('div');
    const title = document.createElement('h2'); title.textContent = '批量 Harness 构建';
    const note = document.createElement('p'); note.textContent = '选择多个 Harness（每个 Harness 指定一个 Model），同时从各自缺失的轮次继续构建。';
    copy.append(title, note);
    const headingActions = document.createElement('div'); headingActions.className = 'harness-batch-heading-actions';
    const concurrency = document.createElement('span'); concurrency.className = 'authoring-batch-status'; concurrency.textContent = selected.length ? `并发 ${selected.length}` : '请选择 Harness';
    const refresh = document.createElement('button'); refresh.type = 'button'; refresh.dataset.ui = 'refresh-draft-batch-adapters'; refresh.textContent = draftState.laneAdapterCheckingId === '__all__' ? '正在检测…' : '刷新 Harness 状态'; refresh.disabled = busy; refresh.addEventListener('click', () => refreshDraftBatchAdapters(draft));
    headingActions.append(concurrency, refresh); heading.append(copy, headingActions); section.appendChild(heading);

    const groups = draftBatchHarnessGroups();
    const pickerPanel = document.createElement('div'); pickerPanel.className = 'harness-batch-picker';
    const pickerLabel = document.createElement('label');
    const pickerCaption = document.createElement('span'); pickerCaption.className = 'field-caption'; pickerCaption.textContent = 'Harness / Model';
    const picker = document.createElement('select'); picker.dataset.ui = 'draft-batch-adapter-picker'; picker.setAttribute('aria-label', 'Harness / Model'); picker.disabled = busy;
    const placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = '请选择 Harness / Model'; picker.appendChild(placeholder);
    groups.forEach(group => {
        const optionGroup = document.createElement('optgroup'); optionGroup.label = group.label;
        group.adapters.forEach(adapter => {
            const configuration = laneAdapterConfiguration(adapter);
            const option = document.createElement('option'); option.value = adapter.id; option.dataset.harness = group.id;
            const reason = laneAdapterIsolationGap(adapter) || laneAdapterUnavailableReason(adapter);
            const status = adapter.eligible ? '' : !laneAdapterChecked(adapter) ? ' · 选择后检测' : ` · 不可用${reason ? `：${reason}` : ''}`;
            const existing = draftState.laneSet?.lanes?.some(lane => lane.adapter.id === adapter.id) ? ' · 已有 Build' : '';
            option.textContent = `${configuration.harnessLabel} / ${configuration.modelLabel}${status}${existing}`;
            optionGroup.appendChild(option);
        });
        picker.appendChild(optionGroup);
    });
    if (draftState.laneAdapters.some(adapter => adapter.id === draftState.laneBatchPickerAdapterId)) picker.value = draftState.laneBatchPickerAdapterId;
    else draftState.laneBatchPickerAdapterId = '';
    picker.addEventListener('change', () => {
        draftState.laneBatchPickerAdapterId = picker.value;
        renderLaneWorkspace();
        queueMicrotask(() => document.querySelector('[data-ui="draft-batch-adapter-picker"]')?.focus());
    });
    pickerLabel.append(pickerCaption, picker);

    const picked = draftState.laneAdapters.find(adapter => adapter.id === draftState.laneBatchPickerAdapterId) || null;
    const pickedConfiguration = picked ? laneAdapterConfiguration(picked) : null;
    const pickedGroup = pickedConfiguration ? groups.find(group => group.id === pickedConfiguration.harnessId) : null;
    const selectedInGroup = pickedGroup?.adapters.find(adapter => draftState.laneBatchAdapterIds.includes(adapter.id)) || null;
    const candidateIds = pickedGroup
        ? [...draftState.laneBatchAdapterIds.filter(id => !pickedGroup.adapters.some(adapter => adapter.id === id)), picked.id]
        : draftState.laneBatchAdapterIds;
    const add = document.createElement('button'); add.type = 'button'; add.className = 'primary'; add.dataset.ui = 'add-draft-batch-harness';
    add.textContent = picked && !laneAdapterChecked(picked) ? '检测并添加' : selectedInGroup ? '更新 Model' : '添加 Harness';
    add.disabled = busy || !picked || selectedInGroup?.id === picked.id || (laneAdapterChecked(picked) && !picked.eligible) || !draftBatchHasCapacity(candidateIds);
    add.addEventListener('click', () => { if (picked) draftBatchAddPickedAdapter(picked.id); });
    pickerPanel.append(pickerLabel, add);
    if (picked) {
        const status = document.createElement('p'); status.className = picked.eligible ? 'harness-batch-picker-status' : 'lane-read-error';
        const reason = laneAdapterIsolationGap(picked) || laneAdapterUnavailableReason(picked);
        status.textContent = picked.eligible
            ? `${pickedConfiguration.harnessLabel} · ${pickedConfiguration.modelLabel} 可执行。`
            : !laneAdapterChecked(picked) ? '添加时会先检测该配置。' : `当前不可用${reason ? `：${reason}` : ''}`;
        pickerPanel.appendChild(status);
        const setupGuide = renderLaneAdapterSetupGuide(picked); if (setupGuide && !picked.eligible) pickerPanel.appendChild(setupGuide);
    }
    section.appendChild(pickerPanel);

    const selectedList = document.createElement('div'); selectedList.className = 'harness-batch-selected'; selectedList.dataset.ui = 'draft-batch-selected-list';
    if (selected.length) {
        const selectedTitle = document.createElement('p'); selectedTitle.textContent = `已选择 ${selected.length} 个 Harness`; selectedList.appendChild(selectedTitle);
        selected.forEach(adapter => {
            const configuration = laneAdapterConfiguration(adapter);
            const row = document.createElement('div'); row.className = 'harness-batch-selected-row'; row.dataset.ui = 'draft-batch-selected-harness'; row.dataset.harness = configuration.harnessId;
            const identity = document.createElement('span'); identity.textContent = `${configuration.harnessLabel} · ${configuration.modelLabel}`;
            const remove = document.createElement('button'); remove.type = 'button'; remove.dataset.ui = 'remove-draft-batch-harness'; remove.textContent = '移除'; remove.disabled = busy;
            remove.setAttribute('aria-label', `移除 ${configuration.harnessLabel}`);
            remove.addEventListener('click', () => draftBatchSetHarnessSelection(groups.find(group => group.id === configuration.harnessId), false));
            row.append(identity, remove); selectedList.appendChild(row);
        });
    }
    section.appendChild(selectedList);

    const launch = document.createElement('div'); launch.className = 'authoring-batch-launch-row harness-batch-launch';
    const roundLabel = document.createElement('label');
    const roundCaption = document.createElement('span'); roundCaption.className = 'field-caption'; roundCaption.textContent = '运行至轮次（留空 = 全部）';
    const roundInput = document.createElement('input'); roundInput.type = 'number'; roundInput.min = '1'; roundInput.max = String(draft.rounds.length); roundInput.step = '1'; roundInput.placeholder = `全部 ${draft.rounds.length} 轮`; roundInput.dataset.ui = 'draft-batch-through-round';
    if (draftState.laneBatchThroughRound !== null) roundInput.value = String(draftState.laneBatchThroughRound);
    roundLabel.append(roundCaption, roundInput);
    const start = document.createElement('button'); start.type = 'button'; start.className = 'primary'; start.dataset.ui = 'start-draft-batch';
    const updateStart = () => {
        const value = roundInput.value.trim();
        const parsed = value ? Number(value) : null;
        const valid = parsed === null || (Number.isInteger(parsed) && parsed >= 1 && parsed <= draft.rounds.length);
        draftState.laneBatchThroughRound = valid ? parsed : draftState.laneBatchThroughRound;
        const rounds = valid ? (parsed ?? draft.rounds.length) : effectiveRound;
        start.textContent = draftState.laneBatchPending ? '正在创建批次…' : `批量构建（${selected.length} Harness × ${rounds} 轮）`;
        start.disabled = busy || !selected.length || !valid || !draftBatchHasCapacity();
    };
    roundInput.disabled = busy;
    roundInput.addEventListener('input', updateStart);
    start.addEventListener('click', () => startDraftBatch(draft));
    updateStart();
    launch.append(roundLabel, start); section.appendChild(launch);
    const message = document.createElement('p'); message.className = draftState.laneBatchError ? 'draft-error' : 'harness-batch-message'; message.setAttribute('aria-live', 'polite');
    message.textContent = draftState.laneBatchError || (selected.length ? `将同时运行 ${selected.length} 个 Harness；已完成的轮次会自动跳过。` : '可选择 1–10 个 Harness；轮次默认跑完整任务。');
    section.appendChild(message);
    const progress = renderDraftBatchProgress(); if (progress) section.appendChild(progress);
    return section;
}

function renderLaneAdapterChoice(eligible, blocked) {
    const chosen = draftState.laneSelection[0] || '';
    const adapter = chosen ? draftState.laneAdapters.find(item => item.id === chosen) : null;
    const configuration = adapter ? laneAdapterConfiguration(adapter) : null;
    const card = document.createElement('section'); card.className = 'lane-adapter-choice';
    const caption = document.createElement('strong'); caption.className = 'lane-config-title'; caption.textContent = '\u6784\u5efa\u914d\u7f6e'; card.appendChild(caption);
    const harnessLabel = document.createElement('label'); harnessLabel.className = 'lane-config-field'; harnessLabel.textContent = 'Harness';
    const harnessSelect = document.createElement('select'); harnessSelect.id = 'lane-harness-select-1'; harnessSelect.dataset.ui = 'lane-harness-select-1';
    const harnessPlaceholder = document.createElement('option'); harnessPlaceholder.value = ''; harnessPlaceholder.textContent = '\u8bf7\u9009\u62e9 Harness'; harnessSelect.appendChild(harnessPlaceholder);
    const harnesses = new Map();
    [...eligible, ...blocked].forEach(item => {
        const itemConfiguration = laneAdapterConfiguration(item);
        if (!harnesses.has(itemConfiguration.harnessId)) harnesses.set(itemConfiguration.harnessId, {label: itemConfiguration.harnessLabel, selectable: false});
        if (laneAdapterSelectable(item)) harnesses.get(itemConfiguration.harnessId).selectable = true;
    });
    harnesses.forEach((entry, harnessId) => {
        const option = document.createElement('option'); option.value = harnessId; option.textContent = entry.selectable ? entry.label : `${entry.label}\uff08\u9700\u914d\u7f6e\uff09`; harnessSelect.appendChild(option);
    });
    harnessSelect.value = configuration?.harnessId || '';
    harnessSelect.addEventListener('change', () => {
        const matches = [...eligible, ...blocked].filter(item => laneAdapterConfiguration(item).harnessId === harnessSelect.value);
        const first = matches.find(laneAdapterSelectable) || matches[0];
        selectLaneAdapter(first?.id || '', '[data-ui="lane-harness-select-1"]');
    });
    harnessLabel.appendChild(harnessSelect); card.appendChild(harnessLabel);
    const modelLabel = document.createElement('label'); modelLabel.className = 'lane-config-field'; modelLabel.textContent = 'Model';
    const select = document.createElement('select'); select.id = 'lane-adapter-select-1'; select.dataset.ui = 'lane-adapter-select-1';
    const placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = '\u8bf7\u9009\u62e9 Model'; select.appendChild(placeholder);
    const selectedHarness = configuration?.harnessId || '';
    const visibleEligible = selectedHarness ? eligible.filter(item => laneAdapterConfiguration(item).harnessId === selectedHarness) : eligible;
    const visibleUnchecked = blocked.filter(item => !laneAdapterChecked(item) && (!selectedHarness || laneAdapterConfiguration(item).harnessId === selectedHarness));
    const visibleBlocked = blocked.filter(item => laneAdapterChecked(item) && (!selectedHarness || laneAdapterConfiguration(item).harnessId === selectedHarness));
    const available = laneAdapterOptionGroup('\u53ef\u7528', visibleEligible, (option, item) => {
        option.textContent = laneAdapterConfiguration(item).modelLabel;
    });
    if (available) select.appendChild(available);
    const unchecked = laneAdapterOptionGroup('\u9009\u62e9\u540e\u68c0\u6d4b', visibleUnchecked, (option, item) => {
        option.textContent = laneAdapterConfiguration(item).modelLabel;
    });
    if (unchecked) select.appendChild(unchecked);
    const unavailable = laneAdapterOptionGroup('\u4e0d\u53ef\u7528', visibleBlocked, (option, item) => {
        const gap = laneAdapterIsolationGap(item);
        option.textContent = `${laneAdapterConfiguration(item).modelLabel} \u00b7 ${laneAdapterIdentity(item)}${gap ? ` \u00b7 ${gap}` : ''}`;
        option.disabled = true;
    });
    if (unavailable) select.appendChild(unavailable);
    select.value = chosen;
    const hint = document.createElement('span'); hint.className = 'lane-adapter-detail'; hint.id = 'lane-adapter-hint-1';
    hint.textContent = '\u9009\u62e9 Harness \u540e\u6307\u5b9a\u6a21\u578b\u3002\u9996\u4e2a Build \u521b\u5efa\u540e\uff0c\u53ef\u518d\u65b0\u5efa\u5176\u4ed6 Harness Build\u3002';
    select.setAttribute('aria-describedby', adapter ? `adapter-reason-${adapter.id}` : hint.id);
    select.addEventListener('change', () => {
        selectLaneAdapter(select.value, '[data-ui="lane-adapter-select-1"]');
    });
    modelLabel.appendChild(select); card.append(modelLabel, hint);
    if (adapter) card.appendChild(renderLaneAdapterDetail(adapter));
    const setupGuide = renderLaneAdapterSetupGuide(adapter); if (setupGuide) card.appendChild(setupGuide);
    return card;
}

// The disabled options explain themselves only once the dropdown is open, so the same reasons stay
// readable as plain text next to it. The list now sits inside a closed disclosure so ~13 rows stop
// separating the two selects from the primary action; nothing is removed from the DOM, and the same
// identity and isolation-gap text keeps reaching visible page text through the select's
// `\u4e0d\u53ef\u7528` optgroup, whose disabled options Chromium still includes in innerText.
function renderLaneBlockedAdapters(blocked) {
    const list = document.createElement('ul'); list.className = 'lane-adapter-blocked'; list.dataset.ui = 'adapter-blocked-list';
    blocked.forEach(adapter => {
        const item = document.createElement('li'); item.textContent = `${adapter.display_name} \u00b7 ${laneAdapterIdentity(adapter)}`;
        const gap = laneAdapterIsolationGap(adapter);
        if (gap) { const safety = document.createElement('span'); safety.textContent = gap; item.appendChild(safety); }
        const trust = laneAdapterTrustNotice(adapter); if (trust) item.appendChild(trust);
        list.appendChild(item);
    });
    // Never `open`: two matrix rows click the first summary and then require exactly one open details.
    const disclosure = document.createElement('details'); disclosure.className = 'lane-adapter-blocked-disclosure'; disclosure.dataset.ui = 'adapter-blocked-disclosure';
    const reveal = document.createElement('summary'); reveal.textContent = `\u4e0d\u53ef\u9009\u9002\u914d\u5668\uff08${blocked.length}\uff09`;
    disclosure.append(reveal, list); return disclosure;
}


function renderNewHarnessBuildCreator(draft) {
    const existing = new Set(draftState.laneSet.lanes.map(lane => lane.adapter.id));
    const candidates = draftState.laneAdapters.filter(adapter => !existing.has(adapter.id));
    const selectable = candidates.filter(laneAdapterSelectable);
    const selected = candidates.find(adapter => adapter.id === draftState.laneNewBuildAdapterId) || null;
    const selectedConfiguration = selected ? laneAdapterConfiguration(selected) : null;
    const creator = document.createElement('section'); creator.className = 'new-harness-build'; creator.dataset.ui = 'new-harness-build';
    const heading = document.createElement('h3'); heading.textContent = `新建 Harness Build ${draftState.laneSet.lanes.length + 1}`;
    const note = document.createElement('p'); note.textContent = '新 Build 会使用独立 Workspace、Attempt 与 Checkpoint，并从第 1 轮开始；已有 Build 不会被修改。';
    creator.append(heading, note);

    const harnessLabel = document.createElement('label'); harnessLabel.className = 'lane-config-field'; harnessLabel.textContent = 'Harness';
    const harnessSelect = document.createElement('select'); harnessSelect.dataset.ui = 'new-build-harness-select'; harnessSelect.disabled = Boolean(draftState.laneAdapterCheckingId);
    const harnessPlaceholder = document.createElement('option'); harnessPlaceholder.value = ''; harnessPlaceholder.textContent = '请选择 Harness'; harnessSelect.appendChild(harnessPlaceholder);
    const harnesses = new Map();
    candidates.forEach(adapter => {
        const configuration = laneAdapterConfiguration(adapter);
        if (!harnesses.has(configuration.harnessId)) harnesses.set(configuration.harnessId, {label: configuration.harnessLabel, adapters: []});
        harnesses.get(configuration.harnessId).adapters.push(adapter);
    });
    harnesses.forEach((group, id) => {
        const option = document.createElement('option'); const canSelect = group.adapters.some(laneAdapterSelectable);
        const reason = laneAdapterUnavailableReason(group.adapters[0]);
        option.value = id;
        option.textContent = canSelect ? group.label : `${group.label}（不可用：${reason || '当前不可执行'}）`;
        harnessSelect.appendChild(option);
    });
    harnessSelect.value = selectedConfiguration?.harnessId || '';
    harnessSelect.addEventListener('change', () => {
        const matches = candidates.filter(adapter => laneAdapterConfiguration(adapter).harnessId === harnessSelect.value);
        const first = matches.find(laneAdapterSelectable) || matches[0];
        draftState.laneNewBuildAdapterId = first?.id || '';
        if (first && !laneAdapterChecked(first)) probeLaneAdapter(first.id, '[data-ui="new-build-harness-select"]');
        else { renderLaneWorkspace(); document.querySelector('[data-ui="new-build-harness-select"]')?.focus(); }
    });
    harnessLabel.appendChild(harnessSelect);

    const modelLabel = document.createElement('label'); modelLabel.className = 'lane-config-field'; modelLabel.textContent = 'Model';
    const modelSelect = document.createElement('select'); modelSelect.dataset.ui = 'new-build-model-select'; modelSelect.disabled = Boolean(draftState.laneAdapterCheckingId) || !selectedConfiguration?.harnessId;
    const modelPlaceholder = document.createElement('option'); modelPlaceholder.value = ''; modelPlaceholder.textContent = '请选择 Model'; modelSelect.appendChild(modelPlaceholder);
    candidates.filter(adapter => !selectedConfiguration?.harnessId || laneAdapterConfiguration(adapter).harnessId === selectedConfiguration.harnessId).forEach(adapter => {
        const option = document.createElement('option'); const reason = laneAdapterUnavailableReason(adapter);
        option.value = adapter.id;
        option.textContent = adapter.eligible || !laneAdapterChecked(adapter)
            ? `${laneAdapterConfiguration(adapter).modelLabel}${laneAdapterChecked(adapter) ? '' : '（选择后检测）'}`
            : `${laneAdapterConfiguration(adapter).modelLabel}（不可用：${reason || '当前不可执行'}）`;
        modelSelect.appendChild(option);
    });
    modelSelect.value = selected?.id || '';
    modelSelect.addEventListener('change', () => {
        draftState.laneNewBuildAdapterId = modelSelect.value;
        const adapter = candidates.find(item => item.id === modelSelect.value);
        if (adapter && !laneAdapterChecked(adapter)) probeLaneAdapter(adapter.id, '[data-ui="new-build-model-select"]');
        else renderLaneWorkspace();
    });
    modelLabel.appendChild(modelSelect);
    creator.append(harnessLabel, modelLabel);
    const setupGuide = renderLaneAdapterSetupGuide(selected); if (setupGuide) creator.appendChild(setupGuide);

    if (!selectable.length) { const empty = document.createElement('p'); empty.className = 'lane-read-error'; empty.textContent = candidates.length ? '其他 Harness 当前不可执行，请根据下拉框提示完成登录或配置。' : '当前没有其他 Harness / Model。'; creator.appendChild(empty); }
    const actions = document.createElement('div'); actions.className = 'new-harness-build-actions';
    const cancel = document.createElement('button'); cancel.type = 'button'; cancel.textContent = '取消'; cancel.disabled = draftState.lanePending; cancel.addEventListener('click', () => { draftState.laneNewBuildOpen = false; draftState.laneNewBuildAdapterId = ''; renderLaneWorkspace(); });
    const recheck = document.createElement('button'); recheck.type = 'button'; recheck.textContent = draftState.laneAdapterCheckingId ? '正在检测…' : '重新检测当前选择'; recheck.disabled = draftState.lanePending || Boolean(draftState.laneAdapterCheckingId) || !selected; recheck.addEventListener('click', () => probeLaneAdapter(selected.id));
    const create = document.createElement('button'); create.type = 'button'; create.className = 'primary'; create.dataset.ui = 'create-harness-build'; create.textContent = draftState.lanePending ? '正在创建…' : '创建 Harness Build'; create.disabled = draftState.lanePending || draftBatchIsActive() || Boolean(draftState.laneAdapterCheckingId) || !selected?.eligible; create.addEventListener('click', () => createHarnessBuild(draft));
    actions.append(cancel, recheck, create); creator.appendChild(actions);
    return creator;
}


function renderHarnessBuildControls(draft) {
    const controls = document.createElement('section'); controls.className = 'harness-build-controls'; controls.dataset.ui = 'harness-build-controls';
    const currentCount = draftState.laneSet?.lanes?.length || 0;
    if (currentCount < MAX_HARNESS_BUILDS_PER_LANE_SET && !draftState.laneNewBuildOpen) {
        const add = document.createElement('button'); add.type = 'button'; add.className = 'primary'; add.dataset.ui = 'new-harness-build-button'; add.textContent = '新建 Harness Build'; add.disabled = draftState.lanePending || draftBatchIsActive();
        add.addEventListener('click', () => { draftState.laneNewBuildOpen = true; draftState.laneNewBuildAdapterId = ''; renderLaneWorkspace(); });
        controls.appendChild(add);
    } else if (draftState.laneNewBuildOpen) controls.appendChild(renderNewHarnessBuildCreator(draft));
    return controls;
}


function renderHarnessBuildWorkspace(draft) {
    const section = document.createElement('section'); section.className = 'harness-build-workspace';
    const header = document.createElement('div'); header.className = 'harness-build-list-header';
    const count = harnessBuildEntries().length;
    const heading = document.createElement('h2'); heading.textContent = `Harness Builds（${count}）`;
    const summary = document.createElement('p'); summary.textContent = '每一项都是一套可独立访问、独立逐轮构建的记录。';
    header.append(heading, summary);
    const list = renderExecutionLanes(draft); list.classList.add('harness-build-list'); list.dataset.ui = 'harness-build-list';
    if (!count) {
        const empty = document.createElement('p'); empty.className = 'lane-read-error'; empty.dataset.ui = 'harness-build-empty'; empty.textContent = '尚无 Harness Build；请从右侧选择 Harness 开始构建。'; list.appendChild(empty);
    }
    if (draftState.laneHistoryReadError) { const warning = document.createElement('p'); warning.className = 'lane-read-error'; warning.textContent = '无法读取部分历史 Harness Build；当前 Build 未受影响。'; list.appendChild(warning); }
    section.append(header, list);
    return section;
}


function taskPackageState() {
    if (!draftState.taskPackage) draftState.taskPackage = {pending: false, result: null, status: '', error: ''};
    return draftState.taskPackage;
}

async function exportCompleteTaskPackage() {
    const draft = draftState.active; const state = taskPackageState();
    if (!draft?.id || state.pending) return;
    const operation = captureWorkspaceOperation(); state.pending = true; state.error = ''; state.status = '\u6b63\u5728\u6821\u9a8c\u5168\u90e8 Harness Build\u3001Checkpoint\u3001\u5bf9\u8bdd\u2026'; renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/task-package/export`, {method: 'POST'});
        const payload = await response.json();
        if (!response.ok) throw new Error(payload?.detail?.code || '\u5bfc\u51fa\u5931\u8d25');
        if (!workspaceOperationIsCurrent(operation)) return;
        state.result = payload; state.status = `\u6574\u5957\u4efb\u52a1\u5305\u5df2\u751f\u6210\uff1a${payload.build_count} \u4e2a Build\uff0c${payload.checkpoint_count} \u4e2a Checkpoint\u3002`;
    } catch (error) { if (workspaceOperationIsCurrent(operation)) state.error = `\u6574\u5957\u4efb\u52a1\u5305\u5bfc\u51fa\u5931\u8d25\uff1a${error.message}`; }
    finally { state.pending = false; if (workspaceOperationIsCurrent(operation)) renderLaneWorkspace(); }
}

function renderTaskPackageWorkspace(draft) {
    const state = taskPackageState(); const result = state.result;
    const section = document.createElement('section'); section.className = 'task-package-workspace'; section.dataset.ui = 'task-package-workspace';
    exportText(section, 'h2', '\u6574\u5957\u4efb\u52a1\u5305');
    exportText(section, 'p', '\u5305\u542b\u4efb\u52a1\u3001Assets\u3001\u5168\u90e8\u5386\u53f2 Harness Builds\u3001\u6a21\u578b\u914d\u7f6e\u3001Token\u3001\u9010 Attempt \u5bf9\u8bdd/Logs\u3001Checkpoint。\u5bfc\u5165\u65f6\u4f1a\u521b\u5efa\u65b0\u4efb\u52a1\uff0c\u4e0d\u8986\u76d6\u5df2\u6709\u6570\u636e\u3002');
    const live = exportText(section, 'p', state.error || state.status, 'export-operation-status'); live.setAttribute('role', state.error ? 'alert' : 'status');
    const build = document.createElement('button'); build.type = 'button'; build.className = 'primary'; build.dataset.ui = 'task-package-export'; build.disabled = state.pending; build.textContent = state.pending ? '\u6b63\u5728\u751f\u6210\u2026' : '\u5bfc\u51fa\u6574\u5957\u4efb\u52a1\u5305\uff08\u6587\u4ef6\u5939 + ZIP\uff09'; build.addEventListener('click', exportCompleteTaskPackage); section.appendChild(build);
    if (result) {
        const card = document.createElement('div'); card.className = 'task-package-result'; card.dataset.ui = 'task-package-result';
        exportText(card, 'p', `\u6587\u4ef6\u5939\uff1a${result.folder_path}`, 'task-package-folder');
        exportText(card, 'p', `manifest SHA-256\uff1a${result.manifest_sha256}`, 'task-package-manifest');
        exportText(card, 'p', `${result.file_count} \u4e2a\u6587\u4ef6 \u00b7 ${result.total_bytes} bytes \u00b7 ZIP ${result.zip_size_bytes} bytes`, 'task-package-size');
        const download = document.createElement('a'); download.className = 'primary export-download'; download.dataset.ui = 'task-package-download'; download.href = `${API}/api/drafts/${encodeURIComponent(draft.id)}/task-package/${encodeURIComponent(result.package_id)}/download`; download.download = result.zip_name || ''; download.textContent = '\u4e0b\u8f7d\u6574\u5957\u4efb\u52a1\u5305 ZIP'; card.appendChild(download); section.appendChild(card);
    }
    return section;
}


function renderLaneWorkspace() {
    const workspace = document.getElementById('draft-workspace'); const draft = draftState.active;
    if (!draft || !draftState.laneMode || draftState.authoringStage !== 'build') return;
    workspace.className = 'draft-workspace lane-workspace'; workspace.replaceChildren();
    const breadcrumb = document.createElement('p'); breadcrumb.className = 'lane-breadcrumb'; breadcrumb.textContent = `\u8fd0\u884c\u5bf9\u6bd4 Lane \u00b7 ${draft.title}`;
    const status = document.createElement('p'); status.className = 'lane-status'; status.setAttribute('aria-live', 'polite'); status.textContent = draftState.laneStatus;
    const header = document.createElement('header'); header.className = 'lane-header'; header.append(breadcrumb, status); workspace.appendChild(header);
    const body = document.createElement('div'); body.className = 'lane-workspace-body';
    if (laneSetIsComplete(draftState.laneSet, draftState.laneBinding, draft)) {
        const provenance = document.createElement('aside'); provenance.className = 'lane-summary';
        const provenanceTitle = document.createElement('h3'); provenanceTitle.textContent = '\u51bb\u7ed3\u6765\u6e90';
        const provenanceText = document.createElement('p'); provenanceText.textContent = `${draftState.laneSet.frozen_snapshot.title} r${draftState.laneSet.draft_revision} \u00b7 ${draftState.laneSet.lanes.length} Lane`;
        provenance.append(provenanceTitle, provenanceText);
        draftState.laneSet.lanes.forEach(lane => {
            const details = document.createElement('details'); const label = document.createElement('summary');
            label.textContent = `${lane.label} \u00b7 ${lane.adapter.display_name || lane.adapter.id} \u00b7 ${lane.adapter.id} \u00b7 ${lane.adapter.version || '\u7248\u672c\u672a\u77e5'} \u00b7 命名空间`;
            details.appendChild(label);
            const entries = ['workspace', 'state', 'log', 'checkpoint'].map(kind => `${kind}: ${lane.namespaces[kind]}`);
            entries.forEach(entry => { const item = document.createElement('p'); item.textContent = entry; details.appendChild(item); });
            provenance.appendChild(details);
        });
        body.append(renderHarnessBuildWorkspace(draft), renderHarnessBatchBuilder(draft), renderTaskPackageWorkspace(draft), provenance); workspace.appendChild(body);
        return;
    }
    body.append(renderHarnessBuildWorkspace(draft), renderHarnessBatchBuilder(draft));
    workspace.appendChild(body);
}

async function loadLaneExecution(draft = draftState.active, sequence = draftState.laneSequence) {
    if (!draft || !draftState.laneSet || !laneOperationIsCurrent(sequence, draft)) return;
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(draftState.laneSet.id)}/execution`);
        if (!response.ok) throw new Error('execution projection failed');
        const projection = await response.json();
        if (!laneOperationIsCurrent(sequence, draft) || !executionProjectionIsCurrent(projection, draft)) return;
        const focusedLane = document.activeElement?.closest?.('[data-ui="execution-lane"]')?.dataset.lane;
        const previous = draftState.laneExecution;
        const terminalFocusLane = focusedLane && previous?.lanes?.some(lane => lane.lane_id === focusedLane && ['starting', 'running', 'publishing', 'cancelling'].includes(lane.status))
            && projection.lanes?.some(lane => lane.lane_id === focusedLane && !['starting', 'running', 'publishing', 'cancelling'].includes(lane.status)) ? focusedLane : null;
        draftState.laneExecution = projection;
        draftState.laneEventGeneration = Math.max(draftState.laneEventGeneration || 0, ...projection.lanes.map(lane => lane.state_generation || 0));
        draftState.laneReadError = false;
        renderLaneWorkspace();
        if (terminalFocusLane) {
            const status = [...document.querySelectorAll('[data-ui="execution-lane"]')]
                .find(card => card.dataset.lane === terminalFocusLane)?.querySelector('[data-ui="lane-status"]');
            if (status) { status.tabIndex = -1; status.focus(); }
        }
        subscribeLaneExecution(draft, projection);
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) { draftState.laneReadError = true; draftState.laneStatus = '\u65e0\u6cd5\u8bfb\u53d6 Lane \u6267\u884c\u72b6\u6001\u3002\u8bf7\u68c0\u67e5\u8fde\u63a5\u540e\u5237\u65b0\u3002'; renderLaneWorkspace(); }
    }
}

function subscribeLaneExecution(draft, projection) {
    stopLaneExecutionUpdates();
    if (!executionProjectionIsCurrent(projection, draft) || !projection?.lanes?.some(lane => ['starting', 'running', 'publishing'].includes(lane.status))) return;
    const sequence = draftState.laneSequence;
    draftState.lanePollTimer = setTimeout(() => {
        draftState.lanePollTimer = null;
        if (laneOperationIsCurrent(sequence, draft)) loadLaneExecution(draft, sequence);
    }, 1000);
}

function stopLaneExecutionUpdates() {
    if (draftState.lanePollTimer !== null) clearTimeout(draftState.lanePollTimer);
    draftState.lanePollTimer = null;
}

async function openLaneWorkspace(draft, lane, button) {
    const label = '\u6253\u5f00 Workspace';
    button.disabled = true;
    button.textContent = '\u6b63\u5728\u6253\u5f00\u2026';
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(draftState.laneSet.id)}/lanes/${encodeURIComponent(lane.id)}/workspace/open`, {method: 'POST'});
        if (!response.ok) throw new Error('workspace open failed');
        button.textContent = '\u5df2\u6253\u5f00 Workspace';
    } catch (_) {
        button.textContent = 'Workspace \u6253\u5f00\u5931\u8d25';
    } finally {
        setTimeout(() => {
            if (!button.isConnected) return;
            button.disabled = false;
            button.textContent = label;
        }, 1600);
    }
}

async function laneCommand(draft, lane, state, command) {
    const sequence = ++draftState.laneSequence;
    const attempt = state.attempts?.[0] || {id: state.active_attempt_id};
    const path = command === 'resume'
        ? `/lanes/${encodeURIComponent(lane.id)}/resume`
        : command === 'cancel'
        ? `/attempts/${encodeURIComponent(state.active_attempt_id || attempt.id)}/cancel`
        : `/attempts/${encodeURIComponent(attempt.id)}/retry`;
    setLanePending(lane.id, true); draftState.laneStatus = command === 'cancel' ? `\u6b63\u5728\u7ec8\u6b62\u7b2c ${state.next_round_position || 1} \u8f6e\u7684\u5b8c\u6574\u8fdb\u7a0b\u6811\u2026` : `\u6b63\u5728\u542f\u52a8\u7b2c ${state.next_round_position || 1} \u8f6e\u2026`; renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(draftState.laneSet.id)}${path}`, {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({expected_draft_revision: draft.revision, expected_state_generation: state.state_generation}),
        });
        if (!response.ok) throw new Error('lane command failed');
        await loadLaneExecution(draft, sequence);
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) draftState.laneStatus = '\u64cd\u4f5c\u672a\u5b8c\u6210\u3002\u73b0\u6709 Attempt \u548c Checkpoint \u4fdd\u6301\u4e0d\u53d8\uff1b\u8bf7\u5237\u65b0 Lane \u72b6\u6001\u540e\u91cd\u8bd5\u3002';
    } finally {
        if (laneOperationIsCurrent(sequence, draft)) { setLanePending(lane.id, false); renderLaneWorkspace(); }
    }
}

async function rebuildLaneRound(draft, lane, state, roundPosition, predecessor) {
    if (!lane?.adapter?.execution_eligible || draftState.lanePendingById[lane.id]) return;
    const sequence = ++draftState.laneSequence;
    setLanePending(lane.id, true);
    draftState.laneStatus = `\u6b63\u5728\u4ece${predecessor ? ` cp${predecessor.round_position}` : '\u521d\u59cb\u5de5\u4f5c\u533a'}\u91cd\u65b0\u6784\u5efa\u7b2c ${roundPosition} \u8f6e\u2026`;
    renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(draftState.laneSet.id)}/lanes/${encodeURIComponent(lane.id)}/rounds/${encodeURIComponent(roundPosition)}/rebuild`, {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                expected_draft_revision: draft.revision,
                expected_state_generation: state.state_generation,
                predecessor_checkpoint_id: predecessor?.id || null,
            }),
        });
        if (!response.ok) throw new Error('rebuild failed');
        if (!laneOperationIsCurrent(sequence, draft)) return;
        delete draftState.laneConversationAttemptById[lane.id];
        await loadLaneExecution(draft, sequence);
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) draftState.laneStatus = '\u91cd\u6784\u672a\u542f\u52a8\u3002\u8bf7\u5237\u65b0 Lane \u72b6\u6001\u786e\u8ba4\u5f53\u524d Checkpoint \u94fe\u540e\u91cd\u8bd5\u3002';
    } finally {
        if (laneOperationIsCurrent(sequence, draft)) { setLanePending(lane.id, false); renderLaneWorkspace(); }
    }
}

async function startLaneRound(draft, lane, state) {
    if (!lane?.adapter?.execution_eligible || !laneSetIsComplete(draftState.laneSet, draftState.laneBinding, draft)) return;
    const sequence = ++draftState.laneSequence;
    const payload = {expected_draft_revision: draft.revision, expected_state_generation: state.state_generation};
    setLanePending(lane.id, true);
    draftState.laneStatus = `\u6b63\u5728\u542f\u52a8\u7b2c ${state.next_round_position} \u8f6e\u2026`;
    renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(draftState.laneSet.id)}/lanes/${encodeURIComponent(lane.id)}/rounds/${encodeURIComponent(state.next_round_position)}/attempts`, {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
        });
        if (!laneOperationIsCurrent(sequence, draft) || !response.ok) return;
        draftState.laneStatus = `\u6b63\u5728\u542f\u52a8\u7b2c ${state.next_round_position} \u8f6e\u2026`;
        await loadLaneExecution(draft, sequence);
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) draftState.laneStatus = '\u65e0\u6cd5\u8bfb\u53d6 Lane \u6267\u884c\u72b6\u6001\u3002\u4e0d\u4f1a\u542f\u52a8\u6216\u8986\u76d6\u4efb\u4f55\u8f6e\u6b21\uff1b\u8bf7\u68c0\u67e5\u8fde\u63a5\u540e\u5237\u65b0\u3002';
    } finally {
        if (laneOperationIsCurrent(sequence, draft)) {
            setLanePending(lane.id, false);
            renderLaneWorkspace();
        }
    }
}

async function createHarnessBuild(draft = draftState.active) {
    const adapter = draftState.laneAdapters.find(item => item.id === draftState.laneNewBuildAdapterId && item.eligible);
    if (!draft || !adapter || draftState.lanePending || !draftState.laneSet || draftState.laneSet.lanes.length >= MAX_HARNESS_BUILDS_PER_LANE_SET) return;
    const sequence = ++draftState.laneSequence; draftState.lanePending = true;
    draftState.laneStatus = `正在创建 Harness Build ${harnessBuildEntries().length + 1} 的独立工作区…`; renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets/${encodeURIComponent(draftState.laneSet.id)}/builds`, {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({base_revision: draft.revision, selection: {adapter_id: adapter.id, generation_parameters: {}}}),
        });
        if (!response.ok) throw new Error(response.status === 409 ? 'build conflict' : 'build creation failed');
        const laneSet = await response.json(); if (!laneOperationIsCurrent(sequence, draft)) return;
        const binding = responseLaneBinding(laneSet, draft);
        if (!laneSetIsComplete(laneSet, binding, draft)) throw new Error('incomplete build creation');
        draftState.laneSet = laneSet; draftState.laneBinding = binding;
        draftState.laneNewBuildOpen = false; draftState.laneNewBuildAdapterId = '';
        localStorage.setItem(laneStorageKey(draft), JSON.stringify(binding));
        await loadLaneExecution(draft, sequence);
        draftState.laneNeedsRefresh = false; draftState.laneStatus = '';
    } catch (_) {
        if (laneOperationIsCurrent(sequence, draft)) draftState.laneStatus = '无法创建新的 Harness Build；已有 Build 与 Checkpoint 未被修改。请刷新后重试。';
    } finally {
        if (laneOperationIsCurrent(sequence, draft)) { draftState.lanePending = false; renderLaneWorkspace(); }
    }
}


async function initializeLaneSet() {
    const draft = draftState.active; const selections = laneSelections();
    if (!draft || draftState.lanePending || draftState.laneAdapterCheckingId || selections.length !== 1 || !selections[0].eligible) return;
    const sequence = ++draftState.laneSequence; draftState.lanePending = true; draftState.laneStatus = `\u6b63\u5728\u4e3a ${selections.length} \u4e2a\u9002\u914d\u5668\u521b\u5efa\u72ec\u7acb\u5de5\u4f5c\u533a\u5e76\u8bb0\u5f55\u6765\u6e90\u2026`; renderLaneWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/lane-sets`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ base_revision: draft.revision, selections: selections.map(adapter => ({ adapter_id: adapter.id, generation_parameters: {} })) }),
        });
        if (!response.ok) throw new Error(response.status === 409 ? 'stale lane initialization' : 'lane initialization failed');
        const laneSet = await response.json(); if (!laneOperationIsCurrent(sequence, draft)) return;
        const binding = laneBindingForSelection(laneSet, draft, selections);
        if (!laneSetIsComplete(laneSet, binding, draft)) throw new Error('incomplete lane initialization');
        draftState.laneSet = laneSet; draftState.laneBinding = binding; localStorage.setItem(laneStorageKey(draft), JSON.stringify(binding)); await loadLaneExecution(draft, sequence); draftState.laneStatus = '';
        draftState.laneNeedsRefresh = false;
    } catch (error) {
        if (laneOperationIsCurrent(sequence, draft)) {
            draftState.laneSet = null;
            draftState.laneNeedsRefresh = true;
            draftState.laneStatus = error.message === 'stale lane initialization'
                ? '\u8bf7\u8fd4\u56de\u4efb\u52a1\u8349\u7a3f\u68c0\u67e5\u6700\u65b0\u4fee\u8ba2\u3002\u672a\u521b\u5efa\u4efb\u4f55 Lane\u3002'
                : '\u521d\u59cb\u5316\u5931\u8d25\uff0c\u672a\u521b\u5efa\u5b8c\u6574\u7684\u5bf9\u6bd4\u914d\u7f6e\u3002\u8bf7\u5237\u65b0\u72b6\u6001\u5e76\u91cd\u8bd5\u3002';
        }
    } finally {
        if (laneOperationIsCurrent(sequence, draft)) { draftState.lanePending = false; renderLaneWorkspace(); }
    }
}

async function loadDraftImportAdapters() {
    const draft = draftState.active;
    if (!draft || draftState.importLoadingAdapters) return;
    const operation = captureWorkspaceOperation();
    const sequence = ++draftState.importAdapterSequence;
    draftState.importLoadingAdapters = true;
    draftState.importStatus = '\u6b63\u5728\u68c0\u67e5\u53ef\u7528 Harness\u2026';
    renderDraftWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/adapters?revision=${encodeURIComponent(draft.revision)}`);
        if (!response.ok) throw new Error('adapter discovery failed');
        const discovery = await response.json();
        if (sequence !== draftState.importAdapterSequence || !workspaceIdentityIsCurrent(operation)) return;
        const adapters = (discovery.adapters || []).filter(adapter =>
            adapter.eligible && adapter.kind !== 'built_in' && adapter.capabilities?.filesystem !== false
        );
        draftState.importAdapters = adapters;
        const selected = adapters.find(adapter => adapter.id === draftState.importAdapterId);
        const codex = adapters.find(adapterIsCodex);
        draftState.importAdapterId = selected?.id || codex?.id || adapters[0]?.id || '';
        draftState.importStatus = adapters.length
            ? (codex ? '\u5df2\u9ed8\u8ba4\u9009\u4e2d Codex\u3002' : '\u672a\u627e\u5230\u53ef\u7528 Codex\uff0c\u8bf7\u624b\u52a8\u9009\u62e9 Harness\u3002')
            : '\u6ca1\u6709\u53ef\u7528\u4e8e\u6587\u6863\u5bfc\u5165\u7684 Harness\u3002';
    } catch (_) {
        if (sequence === draftState.importAdapterSequence && workspaceIdentityIsCurrent(operation)) {
            draftState.importAdapters = [];
            draftState.importAdapterId = '';
            draftState.importStatus = '\u65e0\u6cd5\u52a0\u8f7d Harness\uff1b\u8bf7\u68c0\u67e5\u8fde\u63a5\u540e\u91cd\u8bd5\u3002';
        }
    } finally {
        if (sequence === draftState.importAdapterSequence && workspaceIdentityIsCurrent(operation)) {
            draftState.importLoadingAdapters = false;
            renderDraftWorkspace();
        }
    }
}

function toggleDraftImport() {
    draftState.importExpanded = !draftState.importExpanded;
    renderDraftWorkspace();
    if (draftState.importExpanded && !draftState.importAdapters.length) loadDraftImportAdapters();
}

function importErrorMessage(code) {
    if (code === 'stale_revision') return '\u8349\u7a3f\u5df2\u6709\u65b0\u4fee\u8ba2\uff1b\u8bf7\u91cd\u65b0\u6253\u5f00\u540e\u518d\u5bfc\u5165\u3002';
    if (code === 'adapter_unavailable') return '\u6240\u9009 Harness \u5f53\u524d\u4e0d\u53ef\u7528\uff0c\u4e0d\u4f1a\u81ea\u52a8\u5207\u6362\u3002';
    if (code === 'timed_out') return 'Harness \u89e3\u6790\u8d85\u65f6\uff0c\u5f53\u524d\u8349\u7a3f\u672a\u6539\u52a8\u3002';
    if (code === 'invalid_output') return 'Harness \u8fd4\u56de\u7684\u7ed3\u6784\u4e0d\u5408\u6cd5\uff0c\u5f53\u524d\u8349\u7a3f\u672a\u6539\u52a8\u3002';
    return '\u5bfc\u5165\u5931\u8d25\uff0c\u5f53\u524d\u8349\u7a3f\u672a\u6539\u52a8\u3002';
}

async function importDraftText() {
    const draft = draftState.active;
    const sourceText = draftState.importText;
    const adapterId = draftState.importAdapterId;
    if (!draft || draftState.importPending || !sourceText.trim() || !adapterId) return;
    const operation = captureWorkspaceOperation();
    const sequence = ++draftState.importSequence;
    draftState.importPending = true;
    draftState.importStatus = '正在让 Harness 拆分轮次需求…';
    renderDraftWorkspace();
    try {
        const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/import-preview`, {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({base_revision: draft.revision, adapter_id: adapterId, source_text: sourceText}),
        });
        if (!response.ok) {
            const body = await response.json().catch(() => ({}));
            throw new Error(body.detail?.code || 'import_failed');
        }
        const imported = await response.json();
        if (sequence !== draftState.importSequence || !workspaceIdentityIsCurrent(operation)) return;
        if (!workspaceOperationIsCurrent(operation, true)) {
            draftState.importStatus = '\u5bfc\u5165\u671f\u95f4\u8349\u7a3f\u5df2\u6709\u65b0\u7f16\u8f91\uff1b\u5df2\u4e22\u5f03\u8fc7\u671f\u7ed3\u679c\u3002';
            return;
        }
        draft.title = imported.title;
        draft.rounds = imported.rounds.map(round => ({
            id: null, client_id: null, turn_type: round.turn_type, prompt: round.prompt,
        }));
        draft.rounds.forEach(draftRoundIdentity);
        draftState.selectedRoundId = draft.rounds[0] ? draftRoundIdentity(draft.rounds[0]) : null;
        draftState.openRoundActions = null;
        draft.validation_status = 'incomplete';
        draft.issues = [];
        draftState.importStatus = `\u5df2\u7528 ${imported.adapter_id} \u586b\u5165 ${draft.rounds.length} \u8f6e\uff1b\u8bf7\u68c0\u67e5\u540e\u4fdd\u5b58\u3002`;
        markDraftDirty(false);
    } catch (error) {
        if (sequence === draftState.importSequence && workspaceIdentityIsCurrent(operation)) draftState.importStatus = importErrorMessage(error.message);
    } finally {
        if (sequence === draftState.importSequence && workspaceIdentityIsCurrent(operation)) {
            draftState.importPending = false;
            renderDraftWorkspace();
        }
    }
}

// The toggle lives in the workspace command bar; only the form itself is a panel, so a collapsed
// import costs one ghost button instead of a card wrapped around one button.
function renderDraftImportToggle() {
    const toggle = document.createElement('button');
    toggle.type = 'button'; toggle.className = 'draft-import-toggle';
    const icon = document.createElement('span'); icon.className = 'draft-import-toggle-icon'; icon.setAttribute('aria-hidden', 'true'); icon.textContent = '\u2726';
    const label = document.createElement('span'); label.textContent = 'LLM \u667a\u80fd\u5bfc\u5165\u8bbe\u8ba1\u6848';
    toggle.append(icon, label);
    toggle.setAttribute('aria-expanded', String(draftState.importExpanded));
    toggle.setAttribute('aria-controls', 'draft-import-panel');
    toggle.addEventListener('click', toggleDraftImport);
    return toggle;
}

function renderDraftImportPanel() {
    if (!draftState.importExpanded) return null;
    const panel = document.createElement('section');
    panel.className = 'draft-import-panel';
    panel.id = 'draft-import-panel';
    panel.dataset.ui = 'draft-import';
    const hero = document.createElement('div'); hero.className = 'draft-import-hero';
    const heroIcon = document.createElement('div'); heroIcon.className = 'draft-import-ai-icon'; heroIcon.setAttribute('aria-hidden', 'true'); heroIcon.textContent = 'AI';
    const heroCopy = document.createElement('div');
    const heading = document.createElement('h3'); heading.textContent = 'LLM \u667a\u80fd\u5bfc\u5165\u8bbe\u8ba1\u6848';
    const eyebrow = document.createElement('span'); eyebrow.textContent = 'AI STRUCTURED IMPORT';
    heroCopy.append(eyebrow, heading); hero.append(heroIcon, heroCopy);
    const guidance = document.createElement('p');
    guidance.className = 'draft-import-guidance';
    guidance.textContent = '\u7c98\u8d34 Markdown \u6216\u957f\u9700\u6c42\u6587\u6863\uff1bHarness \u4f1a拆成 1–12 轮任务需求\u3002\u957f\u6587\u672c\u4f1a\u81ea\u52a8\u4fdd\u5b58\u5728\u6b64\u6d4f\u89c8\u5668\uff1b\u89e3\u6790\u7ed3\u679c\u4ec5\u66ff\u6362\u5f53\u524d\u672a\u4fdd\u5b58\u8349\u7a3f\uff0c\u4e0d\u4f1a\u81ea\u52a8\u6784\u5efa\u3002';
    const adapterLabel = document.createElement('label'); adapterLabel.textContent = '\u89e3\u6790 Harness';
    const adapter = document.createElement('select');
    adapter.disabled = draftState.importPending || draftState.importLoadingAdapters || !draftState.importAdapters.length;
    if (!draftState.importAdapters.length) {
        const option = document.createElement('option'); option.value = ''; option.textContent = draftState.importLoadingAdapters ? '\u6b63\u5728\u52a0\u8f7d\u2026' : '\u65e0\u53ef\u7528 Harness'; adapter.appendChild(option);
    } else {
        draftState.importAdapters.forEach(item => {
            const option = document.createElement('option'); option.value = item.id; option.textContent = item.display_name || item.id; option.selected = item.id === draftState.importAdapterId; adapter.appendChild(option);
        });
    }
    adapter.addEventListener('change', () => { draftState.importAdapterId = adapter.value; });
    adapterLabel.appendChild(adapter);
    const sourceLabel = document.createElement('label'); sourceLabel.textContent = '\u9898\u76ee\u957f\u6587\u672c';
    const source = document.createElement('textarea');
    source.rows = 12; source.maxLength = 500000; source.value = draftState.importText; source.disabled = draftState.importPending;
    source.placeholder = '粘贴包含 Round 和本轮要求的完整文档…';
    source.addEventListener('input', () => {
        draftState.importText = source.value;
        autosaveDraftImportText();
        autosaveStatus.textContent = draftState.importAutosaveStatus;
        submit.disabled = draftState.importPending || !draftState.importAdapterId || !draftState.importText.trim();
    });
    sourceLabel.appendChild(source);
    const autosaveStatus = document.createElement('span'); autosaveStatus.className = 'draft-import-autosave'; autosaveStatus.dataset.ui = 'draft-import-autosave'; autosaveStatus.setAttribute('aria-live', 'polite');
    autosaveStatus.textContent = draftState.importAutosaveStatus || '\u957f\u6587\u672c\u5c06\u81ea\u52a8\u4fdd\u5b58\u5728\u6b64\u6d4f\u89c8\u5668';
    sourceLabel.appendChild(autosaveStatus);
    const submit = document.createElement('button');
    submit.type = 'button'; submit.className = 'primary';
    submit.textContent = draftState.importPending ? '\u6b63\u5728\u89e3\u6790\u2026' : '\u89e3\u6790\u5e76\u66ff\u6362\u5f53\u524d\u8349\u7a3f';
    submit.disabled = draftState.importPending || !draftState.importAdapterId || !draftState.importText.trim();
    submit.addEventListener('click', importDraftText);
    const status = document.createElement('p'); status.dataset.ui = 'draft-import-status'; status.setAttribute('aria-live', 'polite'); status.textContent = draftState.importStatus;
    panel.append(hero, guidance, adapterLabel, sourceLabel, submit, status);
    return panel;
}

function renderDraftWorkspace(message = '', failed = false) {
    const workspace = document.getElementById('draft-workspace');
    const draft = draftState.active;
    // Before the early return, so closing a draft restores the full list.
    syncDraftListCollapse();
    if (!draft) { workspace.replaceChildren(); workspace.classList.add('hidden'); return; }
    if (draftState.laneMode && draftState.authoringStage === 'build') { renderLaneWorkspace(); return; }
    const round = activeRound();
    workspace.classList.remove('hidden'); workspace.replaceChildren(); workspace.className = 'draft-workspace';
    const header = document.createElement('div'); header.className = 'draft-workspace-header';
    const back = document.createElement('button'); back.type = 'button'; back.className = 'draft-header-back'; back.textContent = '\u8fd4\u56de\u4efb\u52a1\u8349\u7a3f'; back.addEventListener('click', () => guardDraftNavigation(() => { clearActiveDraft(); renderDraftWorkspace(); }, back));
    const titleLabel = document.createElement('label');
    const titleCaption = document.createElement('span'); titleCaption.className = 'field-caption'; titleCaption.textContent = '\u4efb\u52a1\u540d\u79f0'; titleLabel.appendChild(titleCaption);
    const title = document.createElement('input'); title.value = draft.title; title.placeholder = '\u672a\u547d\u540d\u8349\u7a3f'; title.addEventListener('input', () => { draft.title = title.value; markDraftDirty(false); }); titleLabel.appendChild(title);
    const rounds = document.createElement('span'); rounds.className = 'draft-round-count'; rounds.textContent = `${draft.rounds.length} / 12 \u8f6e`;
    const save = document.createElement('button'); save.type = 'button'; save.textContent = draftState.saving ? '\u4fdd\u5b58\u4e2d\u2026' : '\u4fdd\u5b58\u8349\u7a3f'; save.disabled = draftState.saving; save.addEventListener('click', saveDraft);
    const lanes = document.createElement('button'); lanes.type = 'button'; lanes.className = 'lane-entry primary'; lanes.textContent = '\u8fdb\u5165 Codex \u6784\u5efa \u00b7 \u914d\u7f6e Harness \u4e0e Model';
    const blockingCount = blockingDraftIssues(draft).length;
    const laneBlocked = draftState.dirty || draft.validation_status !== 'ready' || blockingCount > 0;
    lanes.disabled = laneBlocked; lanes.setAttribute('aria-describedby', 'lane-entry-reason'); lanes.addEventListener('click', () => setAuthoringStage('build'));
    const laneReason = document.createElement('span'); laneReason.id = 'lane-entry-reason'; laneReason.className = 'lane-entry-reason';
    // The status sentence beside it already says the draft is ready, so the ready copy only adds what
    // the button does next.
    laneReason.textContent = laneBlocked ? '\u8bf7\u5148\u4fdd\u5b58\u5e76\u5b8c\u6210\u8f6e\u6b21\u4efb\u52a1\u540e\u518d\u6784\u5efa\u3002' : '\u8fdb\u5165\u540e\u4f1a\u4f18\u5148\u9009\u4e2d Codex\u3002';
    const status = document.createElement('p'); status.setAttribute('aria-live', 'polite'); status.textContent = message || draftState.saveMessage || (draft.validation_status !== 'ready' || blockingCount > 0 ? `\u5c1a\u6709 ${blockingCount || 1} \u9879\u5f85\u5b8c\u5584\u3002` : '\u5f53\u524d\u8349\u7a3f\u53ef\u8fdb\u5165\u4e0b\u4e00\u9636\u6bb5');
    // One command bar: identity on the left, every action on the right, and the two explanatory
    // sentences on a shared line beneath them. `status` carries the save and readiness message and
    // stays the header subtree's one and only <p>; two strict locators read it as a descendant.
    // `laneReason` is the Lane button's aria-describedby target, so it stays a separate <span>.
    const lead = document.createElement('div'); lead.className = 'draft-header-lead';
    lead.append(back, titleLabel, rounds);
    const primary = document.createElement('div'); primary.className = 'draft-header-primary';
    primary.append(renderDraftImportToggle(), renderDraftListToggle(), save, lanes);
    const notes = document.createElement('div'); notes.className = 'draft-header-notes';
    notes.append(status, laneReason);
    header.append(lead, primary, notes);
    const body = document.createElement('div'); body.className = 'draft-workspace-body';
    body.append(renderRoundRail(draft));
    if (round) body.append(renderRoundEditor(round));
    body.append(renderDraftSidebar());
    workspace.append(header, ...[renderDraftImportPanel()].filter(Boolean), body);
    syncDraftListCollapse();
    // Only now is the tree connected, so this is the first point at which a textarea can be measured.
    if (failed) workspace.classList.add('draft-save-failed');
}



document.getElementById('authoring-task-tab')?.addEventListener('click', () => setAuthoringStage('tasks'));
document.getElementById('authoring-build-tab')?.addEventListener('click', () => setAuthoringStage('build'));
document.querySelector('.authoring-tabs')?.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const stages = AUTHORING_STAGES.map(([stage]) => stage);
    const current = Math.max(0, stages.indexOf(normalizedAuthoringStage(draftState.authoringStage)));
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? stages.length - 1
        : (current + (event.key === 'ArrowRight' ? 1 : stages.length - 1)) % stages.length;
    const stage = stages[next]; setAuthoringStage(stage);
    document.getElementById(AUTHORING_STAGES[next][1])?.focus();
});

document.addEventListener('input', event => {
    if (event.target.closest('#draft-workspace') && !event.target.closest('[data-ui="draft-import"]')) scheduleDraftValidation();
});
document.addEventListener('change', event => {
    if (event.target.closest('#draft-workspace') && !event.target.closest('[data-ui="draft-import"]')) scheduleDraftValidation();
});

var draftDialogState = null;

function draftSnapshotPayload(draft) {
    return {
        base_revision: draft.revision,
        title: draft.title,
        rounds: draft.rounds.map(round => ({
            id: round.id,
            turn_type: round.turn_type,
            prompt: round.prompt,
        })),
    };
}

function draftSnapshotBindings(draft) {
    return draft.rounds.map(round => ({
        round,
    }));
}

function rebaseDraftAfterSave(workingDraft, sentBindings, savedDraft) {
    sentBindings.forEach(({ round: workingRound }, roundIndex) => {
        const savedRound = savedDraft.rounds[roundIndex];
        if (!workingRound || !savedRound) return;
        if (!workingRound.id) {
            const clientId = workingRound.client_id;
            workingRound.id = savedRound.id;
            delete workingRound.client_id;
            if (draftState.selectedRoundId === clientId) draftState.selectedRoundId = savedRound.id;
        }
    });
    workingDraft.revision = savedDraft.revision;
    workingDraft.validation_status = savedDraft.validation_status;
    workingDraft.issues = savedDraft.issues;
}

function guardDraftNavigation(continuation, trigger) {
    if (!draftState.active || !draftState.dirty) {
        continuation();
        return;
    }
    openUnsavedChangesDialog(continuation, trigger);
}

function openUnsavedChangesDialog(continuation, trigger) {
    draftDialogState = { kind: 'unsaved', continuation, trigger, pending: false };
    renderConfirmationDialog();
}

async function loadDrafts() {
    const sequence = draftState.listSequence + 1;
    draftState.listSequence = sequence;
    const container = document.getElementById('draft-list');
    if (!draftState.drafts.length) container.textContent = '\u6b63\u5728\u52a0\u8f7d\u4efb\u52a1\u8349\u7a3f\u2026';
    try {
        const response = await fetch(`${API}/api/drafts`);
        if (sequence !== draftState.listSequence || draftState.longHorizonMode !== 'drafts') return;
        if (!response.ok) throw new Error('\u65e0\u6cd5\u52a0\u8f7d\u4efb\u52a1\u8349\u7a3f');
        const drafts = await response.json();
        if (sequence !== draftState.listSequence || draftState.longHorizonMode !== 'drafts') return;
        draftState.drafts = drafts;
        draftState.listError = '';
        renderDraftList();
    } catch (error) {
        if (sequence !== draftState.listSequence || draftState.longHorizonMode !== 'drafts') return;
        draftState.listError = '\u65e0\u6cd5\u52a0\u8f7d\u4efb\u52a1\u8349\u7a3f\u3002\u8bf7\u68c0\u67e5\u8fde\u63a5\u540e\u91cd\u8bd5\u3002';
        renderDraftList();
    }
}

function beginRenameDraft(draft) {
    draftState.renamingId = draft.id;
    draftState.renameTitle = draft.title;
    renderDraftList();
    document.getElementById(`draft-rename-${draft.id}`)?.focus();
}

function cancelRenameDraft() {
    draftState.renamingId = null;
    draftState.renameTitle = '';
    renderDraftList();
}

async function saveRenameDraft(draft) {
    const targetId = draft.id;
    const title = draftState.renameTitle;
    if (draftState.active?.id === targetId) {
        draftState.active.title = title;
        markDraftDirty(false);
        const saved = await saveDraft();
        if (saved) {
            draftState.renamingId = null;
            draftState.renameTitle = '';
        }
        renderDraftList();
        return saved;
    }
    const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}`);
    if (!response.ok) throw new Error('\u65e0\u6cd5\u6253\u5f00\u4efb\u52a1\u8349\u7a3f');
    const snapshot = await response.json();
    if (snapshot.id !== targetId) return false;
    snapshot.title = title;
    const saved = await fetch(`${API}/api/drafts/${encodeURIComponent(snapshot.id)}/snapshot`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(draftSnapshotPayload(snapshot)),
    });
    if (!saved.ok) throw new Error(saved.status === 409 ? '\u4fdd\u5b58\u51b2\u7a81' : '\u4fdd\u5b58\u5931\u8d25');
    const updated = await saved.json();
    if (updated.id !== targetId) return false;
    if (draftState.renamingId === targetId) {
        draftState.renamingId = null;
        draftState.renameTitle = '';
    }
    await loadDrafts();
    return true;
}

async function duplicateDraft(draft) {
    const targetId = draft.id;
    if (draftState.active && draftState.dirty) {
        guardDraftNavigation(() => duplicateDraftNow(targetId), document.activeElement);
        return;
    }
    return duplicateDraftNow(targetId);
}

function currentDraftById(draftId) {
    if (draftState.active?.id === draftId) return draftState.active;
    return draftState.drafts.find(draft => draft.id === draftId) || null;
}

async function duplicateDraftNow(draftId) {
    const draft = currentDraftById(draftId);
    if (!draft) throw new Error('draft unavailable');
    const operation = captureWorkspaceOperation();
    const response = await fetch(`${API}/api/drafts/${encodeURIComponent(draft.id)}/duplicate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ base_revision: draft.revision }),
    });
    if (!workspaceOperationIsCurrent(operation, true)) {
        await loadDrafts();
        return null;
    }
    if (!response.ok) throw new Error(response.status === 409 ? '\u590d\u5236\u51b2\u7a81' : '\u590d\u5236\u5931\u8d25');
    const copied = await response.json();
    if (!workspaceOperationIsCurrent(operation, true)) {
        await loadDrafts();
        return null;
    }
    replaceActiveDraft(copied);
    draftState.dirty = false;
    draftState.editGeneration = 0;
    await loadDrafts();
    const applied = captureWorkspaceOperation();
    if (!workspaceOperationIsCurrent(applied, true)) return null;
    renderDraftWorkspace('\u5df2\u590d\u5236\u5e76\u6253\u5f00\u65b0\u8349\u7a3f\u3002');
    return copied;
}

function openConfirmationDialog({ title, message, target, trigger, onConfirm, confirmText }) {
    if (!target?.id || !target?.title || target.revision === undefined) {
        draftState.listError = '\u65e0\u6cd5\u786e\u8ba4\u5220\u9664\uff1a\u76ee\u6807\u4fe1\u606f\u4e0d\u5b8c\u6574\u3002';
        renderDraftList();
        return;
    }
    draftDialogState = { title, message, target, trigger, onConfirm, confirmText, pending: false, failed: false };
    renderConfirmationDialog();
}

function closeConfirmationDialog() {
    const trigger = draftDialogState?.trigger;
    draftDialogState = null;
    document.getElementById('draft-dialog').replaceChildren();
    trigger?.focus();
}

function renderConfirmationDialog() {
    const host = document.getElementById('draft-dialog');
    host.replaceChildren();
    if (!draftDialogState) return;
    const overlay = document.createElement('div');
    overlay.className = 'draft-dialog-backdrop';
    const dialog = document.createElement('section');
    dialog.className = 'draft-dialog';
    dialog.setAttribute('role', 'dialog');
    dialog.setAttribute('aria-modal', 'true');
    dialog.tabIndex = -1;
    const unsaved = draftDialogState.kind === 'unsaved';
    dialog.setAttribute('aria-label', unsaved ? '未保存的更改' : draftDialogState.title);
    const heading = document.createElement('h3');
    heading.textContent = unsaved ? '未保存的更改' : draftDialogState.title;
    const consequence = document.createElement('p');
    consequence.textContent = unsaved
        ? '保存、放弃或取消当前操作。取消会保留草稿。'
        : draftDialogState.message;
    const state = document.createElement('p');
    state.setAttribute('aria-live', 'polite');
    state.textContent = draftDialogState.pending
        ? (unsaved ? '正在保存…' : '\u6b63\u5728\u5220\u9664\u2026')
        : draftDialogState.failed
            ? '\u5220\u9664\u5931\u8d25\uff0c\u672a\u5220\u9664\u4efb\u4f55\u5185\u5bb9\u3002\u8bf7\u91cd\u8bd5\u3002'
            : '';
    const actions = document.createElement('div');
    actions.className = 'draft-dialog-actions';
    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.textContent = unsaved ? '取消' : '\u7ee7\u7eed\u7f16\u8f91\u8349\u7a3f';
    cancel.disabled = draftDialogState.pending;
    cancel.addEventListener('click', closeConfirmationDialog);
    const confirm = document.createElement('button');
    confirm.type = 'button';
    confirm.className = unsaved ? '' : 'destructive';
    confirm.textContent = unsaved ? '放弃更改' : (draftDialogState.confirmText || '\u5220\u9664\u8349\u7a3f');
    confirm.disabled = draftDialogState.pending;
    confirm.addEventListener('click', async () => {
        if (unsaved) {
            const continuation = draftDialogState.continuation;
            closeConfirmationDialog();
            continuation();
            return;
        }
        draftDialogState.pending = true;
        draftDialogState.failed = false;
        renderConfirmationDialog();
        try {
            await draftDialogState.onConfirm(draftDialogState.target);
        } catch (error) {
            draftDialogState.pending = false;
            draftDialogState.failed = true;
            renderConfirmationDialog();
        }
    });
    actions.append(cancel, confirm);
    if (unsaved) {
        const save = document.createElement('button');
        save.type = 'button';
        save.className = 'primary';
        save.textContent = '保存';
        save.disabled = draftDialogState.pending;
        save.addEventListener('click', async () => {
            draftDialogState.pending = true;
            renderConfirmationDialog();
            const saved = await saveDraft();
            if (saved && draftDialogState?.kind === 'unsaved') {
                const continuation = draftDialogState.continuation;
                closeConfirmationDialog();
                continuation();
            } else if (draftDialogState?.kind === 'unsaved') {
                draftDialogState.pending = false;
                renderConfirmationDialog();
            }
        });
        actions.appendChild(save);
    }
    dialog.append(heading, consequence, state, actions);
    overlay.appendChild(dialog);
    overlay.addEventListener('keydown', event => {
        if (event.key === 'Escape') {
            event.preventDefault();
            if (draftDialogState.pending) {
                dialog.focus();
                return;
            }
            closeConfirmationDialog();
        }
        if (event.key !== 'Tab') return;
        if (draftDialogState.pending) {
            event.preventDefault();
            dialog.focus();
            return;
        }
        const controls = Array.from(dialog.querySelectorAll('button:not(:disabled)'));
        if (!controls.length) return;
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (event.shiftKey && document.activeElement === first) {
            event.preventDefault();
            last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
            event.preventDefault();
            first.focus();
        }
    });
    host.appendChild(overlay);
    (draftDialogState.pending ? dialog : cancel).focus();
}

function requestDeleteDraft(draft, trigger) {
    const targetId = draft.id;
    if (draftState.active?.id === targetId && draftState.dirty) {
        guardDraftNavigation(() => requestDeleteDraftNow(targetId, trigger), trigger);
        return;
    }
    requestDeleteDraftNow(targetId, trigger);
}

function requestDeleteDraftNow(draftId, trigger) {
    const draft = currentDraftById(draftId);
    if (!draft) {
        draftState.listError = '\u65e0\u6cd5\u786e\u8ba4\u5220\u9664\uff1a\u76ee\u6807\u5df2\u4e0d\u5b58\u5728\u3002';
        renderDraftList();
        return;
    }
    if (!draft.id || !draft.title || draft.revision === undefined) {
        draftState.blockedDeleteId = draftId;
        draftState.listError = '\u65e0\u6cd5\u786e\u8ba4\u5220\u9664\uff1a\u76ee\u6807\u4fe1\u606f\u4e0d\u5b8c\u6574\u3002';
        renderDraftList();
        return;
    }
    openConfirmationDialog({
        title: '\u5220\u9664\u8349\u7a3f\uff1f',
        message: `\u5c06\u6c38\u4e45\u5220\u9664\u201c${draft.title}\u201d\u53ca\u5176\u7f16\u8f91\u5386\u53f2\u3002\u6b64\u64cd\u4f5c\u65e0\u6cd5\u64a4\u9500\u3002`,
        target: draft,
        trigger,
        onConfirm: async target => {
            const current = currentDraftById(target.id);
            if (!current) throw new Error('delete target unavailable');
            const response = await fetch(`${API}/api/drafts/${encodeURIComponent(current.id)}`, {
                method: 'DELETE',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ base_revision: current.revision }),
            });
            if (!response.ok) throw new Error('delete failed');
            if (draftState.active?.id === current.id) clearActiveDraft();
            closeConfirmationDialog();
            await loadDrafts();
            renderDraftWorkspace();
        },
    });
}

// Class and label only: collapsing the list must never re-render it, or toggling from a dirty draft
// would trip the navigation guard and lose the author's working copy.
function syncDraftListCollapse() {
    const container = document.getElementById('draft-list');
    if (!container) return;
    const collapsed = Boolean(draftState.active) && !draftState.listExpanded;
    container.classList.toggle('has-open-draft', collapsed);
    const toggle = document.querySelector('.draft-list-toggle');
    if (!toggle) return;
    toggle.textContent = collapsed ? '\u5c55\u5f00\u5168\u90e8\u8349\u7a3f' : '\u6536\u8d77\u5168\u90e8\u8349\u7a3f';
    toggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
}

// While a draft workspace is open the list header and cards only repeat what the workspace header
// already shows, so `#draft-list` collapses away and this disclosure lives in the command bar beside
// the other workspace-level actions. Returning to the list stays the separate back-to-drafts button —
// a second control with that accessible name would break the strict role lookups the suites depend on.
// This one only mutates classes, which is what keeps renaming or switching to another draft reachable
// while the open draft is still dirty.
function renderDraftListToggle() {
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'draft-list-toggle';
    toggle.dataset.ui = 'draft-list-toggle';
    toggle.setAttribute('aria-controls', 'draft-list');
    toggle.addEventListener('click', () => {
        draftState.listExpanded = !draftState.listExpanded;
        syncDraftListCollapse();
    });
    return toggle;
}

function renderDraftList() {
    const container = document.getElementById('draft-list');
    container.replaceChildren();
    // After the wipe, so the collapsed state is reapplied to the rebuilt list.
    syncDraftListCollapse();
    const header = document.createElement('div');
    header.className = 'draft-list-header';
    const heading = document.createElement('h3');
    heading.textContent = '\u4efb\u52a1\u8349\u7a3f';
    const create = document.createElement('button');
    create.type = 'button';
    create.className = 'primary';
    create.textContent = '+ \u65b0\u5efa\u4efb\u52a1\u8349\u7a3f';
    create.addEventListener('click', () => createDraft().catch(error => {
        draftState.listError = error.message;
        renderDraftList();
    }));
    const packageTools = document.createElement('div'); packageTools.className = 'task-package-import-tools'; packageTools.dataset.ui = 'task-package-import-tools';
    const zipInput = document.createElement('input'); zipInput.type = 'file'; zipInput.accept = '.zip,application/zip'; zipInput.className = 'hidden'; zipInput.id = 'task-package-zip-input';
    const zipButton = document.createElement('button'); zipButton.type = 'button'; zipButton.textContent = '\u5bfc\u5165\u4efb\u52a1\u5305 ZIP'; zipButton.disabled = taskPackageImportState.pending; zipButton.addEventListener('click', () => zipInput.click());
    zipInput.addEventListener('change', () => { const file = zipInput.files?.[0]; if (file) importTaskPackageZip(file); });
    const folderButton = document.createElement('button'); folderButton.type = 'button'; folderButton.textContent = '\u5bfc\u5165\u6587\u4ef6\u5939'; folderButton.dataset.ui = 'task-package-folder-import'; folderButton.disabled = taskPackageImportState.pending; folderButton.addEventListener('click', importTaskPackageFolder);
    packageTools.append(zipInput, zipButton, folderButton);
    header.append(heading, create, packageTools);
    container.appendChild(header);
    if (taskPackageImportState.status || taskPackageImportState.error) {
        const packageStatus = document.createElement('p'); packageStatus.className = taskPackageImportState.error ? 'draft-error' : 'task-package-status'; packageStatus.dataset.ui = 'task-package-import-status'; packageStatus.setAttribute('role', taskPackageImportState.error ? 'alert' : 'status'); packageStatus.textContent = taskPackageImportState.error || taskPackageImportState.status; container.appendChild(packageStatus);
    }
    if (draftState.listError) {
        const error = document.createElement('p');
        error.className = 'draft-error';
        error.textContent = draftState.listError;
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.textContent = '\u91cd\u65b0\u52a0\u8f7d\u4efb\u52a1\u8349\u7a3f';
        retry.addEventListener('click', loadDrafts);
        container.append(error, retry);
    }
    if (!draftState.drafts.length) {
        const empty = document.createElement('p');
        empty.className = 'draft-empty-heading';
        empty.textContent = '\u8fd8\u6ca1\u6709\u4efb\u52a1\u8349\u7a3f';
        const body = document.createElement('p');
        body.className = 'draft-empty-body';
        body.textContent = '\u4ece\u4e00\u4e2a 5\u201312 \u8f6e\u7684\u6e38\u620f\u6539\u52a8\u4efb\u52a1\u5f00\u59cb\u3002\u6bcf\u8f6e\u5199\u4e00\u6761\u5f53\u8f6e\u7528\u6237\u9700\u6c42，然后选择 Harness 开始构建。';
        container.append(empty, body);
        return;
    }
    draftState.drafts.forEach(draft => {
        const card = document.createElement('article');
        card.className = 'draft-card';
        const complete = typeof draft.id === 'string' && draft.id
            && typeof draft.title === 'string' && draft.title.trim()
            && Number.isInteger(draft.round_count) && typeof draft.updated_at === 'string';
        if (!complete) card.classList.add('draft-card-incomplete');
        const open = document.createElement('button');
        open.type = 'button';
        open.className = 'draft-card-open';
        open.title = draft.title || '未命名草稿';
        open.setAttribute('aria-label', draft.title || '未命名草稿');
        open.disabled = !complete;
        const title = document.createElement('strong');
        title.textContent = draft.title || '未命名草稿';
        const metadata = document.createElement('span');
        if (!complete) {
            metadata.className = 'draft-card-incomplete-label';
            metadata.textContent = '草稿信息不完整';
            open.append(title, metadata);
        } else {
        const status = draft.validation_status === 'ready'
            ? '\u5f53\u524d\u8349\u7a3f\u53ef\u8fdb\u5165\u4e0b\u4e00\u9636\u6bb5'
            : '\u5f85\u5b8c\u5584';
        const statusText = document.createElement('span');
        statusText.className = 'draft-card-status';
        statusText.textContent = status;
        const roundCount = document.createElement('span');
        roundCount.className = 'draft-card-round-count';
        roundCount.textContent = `${draft.round_count} / 12 \u8f6e`;
        const savedAt = document.createElement('time');
        savedAt.className = 'draft-card-saved-at';
        savedAt.dateTime = draft.updated_at;
        savedAt.textContent = new Date(draft.updated_at).toLocaleString();
        metadata.append(statusText, document.createTextNode(' \u00b7 '), roundCount, document.createTextNode(' \u00b7 '), savedAt);
            open.append(title, metadata);
        }
        if (complete) open.addEventListener('click', () => openDraft(draft.id));
        const actions = document.createElement('div');
        actions.className = 'draft-card-actions';
        if (draftState.renamingId === draft.id) {
            const field = document.createElement('input');
            field.type = 'text';
            field.id = `draft-rename-${draft.id}`;
            field.setAttribute('aria-label', '\u4efb\u52a1\u540d\u79f0');
            field.value = draftState.renameTitle;
            field.addEventListener('input', () => { draftState.renameTitle = field.value; });
            field.addEventListener('keydown', event => {
                if (event.key === 'Enter') saveRenameDraft(draft).catch(error => {
                    draftState.listError = error.message;
                    renderDraftList();
                });
                if (event.key === 'Escape') cancelRenameDraft();
            });
            const save = document.createElement('button');
            save.type = 'button';
            save.textContent = '\u4fdd\u5b58\u540d\u79f0';
            save.addEventListener('click', () => saveRenameDraft(draft).catch(error => {
                draftState.listError = error.message;
                renderDraftList();
            }));
            const cancel = document.createElement('button');
            cancel.type = 'button';
            cancel.textContent = '\u53d6\u6d88\u91cd\u547d\u540d';
            cancel.addEventListener('click', cancelRenameDraft);
            actions.append(field, save, cancel);
        } else {
            const disclosure = document.createElement('details');
            disclosure.className = 'draft-card-actions-disclosure';
            const summary = document.createElement('summary');
            summary.textContent = '\u66f4\u591a\u64cd\u4f5c';
            const menu = document.createElement('div');
            menu.className = 'draft-card-action-menu';
            const rename = document.createElement('button');
            rename.type = 'button';
            rename.textContent = '\u91cd\u547d\u540d';
            rename.addEventListener('click', () => beginRenameDraft(draft));
            const copy = document.createElement('button');
            copy.type = 'button';
            copy.textContent = '\u590d\u5236';
            copy.addEventListener('click', () => duplicateDraft(draft).catch(error => {
                draftState.listError = error.message;
                renderDraftList();
            }));
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.className = 'destructive';
            remove.textContent = '\u5220\u9664';
            remove.disabled = draftState.blockedDeleteId === draft.id;
            remove.addEventListener('click', () => requestDeleteDraft(draft, remove));
            menu.append(rename, copy, remove);
            disclosure.append(summary, menu);
            actions.appendChild(disclosure);
        }
        card.append(open, actions);
        container.appendChild(card);
    });
}

async function finishTaskPackageImport(response) {
    const payload = await response.json();
    if (!response.ok) throw new Error(payload?.detail?.code || '\u5bfc\u5165\u5931\u8d25');
    taskPackageImportState.status = `\u5df2\u5bfc\u5165\u201c${payload.title}\u201d\uff0c${payload.build_count} \u4e2a Build\uff0c${payload.checkpoint_count} \u4e2a Checkpoint\u3002`;
    await loadDrafts();
    await openDraft(payload.draft_id);
}

async function importTaskPackageZip(file) {
    if (taskPackageImportState.pending) return;
    taskPackageImportState.pending = true; taskPackageImportState.error = ''; taskPackageImportState.status = '\u6b63\u5728\u6821\u9a8c\u5e76\u5bfc\u5165 ZIP\u2026'; renderDraftList();
    try {
        const response = await fetch(`${API}/api/drafts/task-packages/import/zip`, {method: 'POST', headers: {'Content-Type': 'application/zip'}, body: file});
        await finishTaskPackageImport(response);
    } catch (error) { taskPackageImportState.error = `\u4efb\u52a1\u5305 ZIP \u5bfc\u5165\u5931\u8d25\uff1a${error.message}`; }
    finally { taskPackageImportState.pending = false; renderDraftList(); }
}

async function importTaskPackageFolder() {
    if (taskPackageImportState.pending) return;
    taskPackageImportState.pending = true; taskPackageImportState.error = ''; taskPackageImportState.status = '\u8bf7\u9009\u62e9\u4efb\u52a1\u5305\u6587\u4ef6\u5939\u2026'; renderDraftList();
    try {
        const pickerResponse = await fetch(`${API}/api/drafts/folder-picker`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({initial_path: taskPackageImportState.folderPath || null})});
        const selection = await pickerResponse.json().catch(() => ({}));
        if (!pickerResponse.ok) throw new Error(selection?.detail?.code || '\u65e0\u6cd5\u6253\u5f00\u76ee\u5f55\u9009\u62e9\u5668');
        if (!selection.path) { taskPackageImportState.status = ''; return; }
        taskPackageImportState.folderPath = selection.path;
        taskPackageImportState.status = '\u6b63\u5728\u6821\u9a8c\u5e76\u5bfc\u5165\u6587\u4ef6\u5939\u2026'; renderDraftList();
        const folderPath = selection.path;
        const response = await fetch(`${API}/api/drafts/task-packages/import/folder`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({folder_path: folderPath})});
        await finishTaskPackageImport(response);
    } catch (error) { taskPackageImportState.error = `\u4efb\u52a1\u5305\u6587\u4ef6\u5939\u5bfc\u5165\u5931\u8d25\uff1a${error.message}`; }
    finally { taskPackageImportState.pending = false; renderDraftList(); }
}

function esc(s) { if(!s) return ''; return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
// Standalone authoring bootstrap. The batch script mounts itself after this file.
(async () => {
    await loadRuntimeConfig();
    showViewNow('authoring');
})();
