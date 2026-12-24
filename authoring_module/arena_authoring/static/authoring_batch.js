(() => {
    'use strict';

    const API = window.ARENA_AUTHORING_API_BASE || '.';
    const ROOT_STORAGE_KEY = 'arena-authoring-batch-root:v1';
    const ACTIVE_STORAGE_KEY = 'arena-authoring-batch-active:v1';
    const PASSTHROUGH_PARSER_ID = '__md_rounds__';
    const TERMINAL_BATCH_STATES = new Set(['completed', 'partial', 'failed', 'cancelled']);
    const STATUS_LABELS = {
        queued: '排队中', preparing: '准备题目', running: '构建中', completed: '已完成',
        partial: '部分完成', failed: '失败', cancelled: '已取消',
    };
    const state = {
        expanded: false,
        rootPath: localStorage.getItem(ROOT_STORAGE_KEY) || '',
        folderPending: false,
        adapters: [],
        parserAdapterId: PASSTHROUGH_PARSER_ID,
        targetAdapterIds: new Set(),
        scan: null,
        selectedGames: new Set(),
        concurrency: 8,
        throughRound: null,
        pending: false,
        adapterPending: false,
        message: '',
        error: '',
        active: null,
        timer: null,
    };

    function element(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text != null) node.textContent = text;
        return node;
    }

    function adapterEligible(adapter) {
        return Boolean(
            adapter?.eligible
            && (adapter.kind !== 'built_in' || adapter.id === 'builtin-python')
            && adapter.capabilities?.filesystem !== false
        );
    }

    function preferredTarget(adapters) {
        return adapters.find(item => adapterEligible(item) && item.id === 'builtin-python')
            || adapters.find(item => adapterEligible(item) && item.id !== 'folder-draft+local')
            || null;
    }

    function errorMessage(code) {
        const messages = {
            folder_picker_unavailable: '无法打开系统目录选择器；仍可直接输入目录路径。',
            source_root_unavailable: '找不到输入根目录。',
            source_games_not_found: '目录下没有识别到游戏题目。',
            source_round_sequence_invalid: '某个游戏的轮次不是连续的 1–N，或不在 1–12 轮范围内。',
            source_encoding_invalid: 'Prompt 必须是 UTF-8 文本。',
            source_payload_quota: '某个游戏的附件超过安全配额。',
            source_path_invalid: '输入目录包含符号链接或越界路径。',
            parser_adapter_unavailable: '解析 Harness 当前不可用。',
            codex_upgrade_required: 'Codex 版本过旧，无法使用所选模型；请更新 Codex ACP 后重试。',
            target_adapter_unavailable: '至少一个目标 Harness 当前不可用。',
            target_already_active: '相同游戏与 Harness 已经在另一个批次中运行。',
        };
        return messages[code] || `批量操作失败（${code || 'unknown'}）。`;
    }

    async function responseBody(response) {
        const body = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(body.detail?.code || 'request_failed');
        return body;
    }

    async function loadAdapters(force = false) {
        if (state.adapterPending || (state.adapters.length && !force)) return;
        state.adapterPending = true;
        state.error = '';
        state.message = '正在检测 Harness…';
        render();
        try {
            const response = await fetch(`${API}/api/drafts/batch/adapters?refresh=${force ? 'true' : 'false'}`);
            const discovery = await responseBody(response);
            state.adapters = discovery.adapters || [];
            const eligibleIds = new Set(state.adapters.filter(adapterEligible).map(item => item.id));
            if (state.parserAdapterId !== PASSTHROUGH_PARSER_ID && !eligibleIds.has(state.parserAdapterId)) {
                state.parserAdapterId = PASSTHROUGH_PARSER_ID;
            }
            state.targetAdapterIds = new Set(
                [...state.targetAdapterIds].filter(adapterId => eligibleIds.has(adapterId))
            );
            if (!state.targetAdapterIds.size) {
                const target = preferredTarget(state.adapters);
                if (target) state.targetAdapterIds.add(target.id);
            }
            state.message = state.adapters.some(adapterEligible)
                ? '已加载当前服务可用的 Harness。'
                : '当前没有可执行的外部 Harness。';
        } catch (error) {
            state.error = errorMessage(error.message);
            state.message = '';
        } finally {
            state.adapterPending = false;
            render();
        }
    }

    async function scanSources() {
        if (state.pending || !state.rootPath.trim()) return;
        state.pending = true;
        state.error = '';
        state.message = '正在只读扫描游戏目录…';
        localStorage.setItem(ROOT_STORAGE_KEY, state.rootPath.trim());
        render();
        try {
            const response = await fetch(`${API}/api/drafts/batch/scan`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({root_path: state.rootPath.trim()}),
            });
            state.scan = await responseBody(response);
            state.rootPath = state.scan.root_path;
            state.selectedGames = new Set(state.scan.games.map(game => game.game_key));
            state.message = `识别到 ${state.scan.game_count} 个游戏、${state.scan.round_count} 轮；源目录未写入任何标记。`;
        } catch (error) {
            state.scan = null;
            state.selectedGames.clear();
            state.error = errorMessage(error.message);
            state.message = '';
        } finally {
            state.pending = false;
            render();
        }
    }

    async function pickSourceFolder() {
        if (state.pending || state.folderPending) return;
        state.folderPending = true;
        state.error = '';
        let selectedPath = '';
        render();
        try {
            const response = await fetch(`${API}/api/drafts/folder-picker`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({initial_path: state.rootPath.trim() || null}),
            });
            const payload = await responseBody(response);
            if (payload.path) {
                selectedPath = payload.path;
                state.rootPath = payload.path;
                state.scan = null;
                state.selectedGames.clear();
                localStorage.setItem(ROOT_STORAGE_KEY, payload.path);
            }
        } catch (error) {
            state.error = errorMessage(error.message);
        } finally {
            state.folderPending = false;
            render();
        }
        if (selectedPath) await scanSources();
    }

    function selectedTargets() {
        return state.adapters.filter(item => state.targetAdapterIds.has(item.id) && adapterEligible(item));
    }

    async function startBatch() {
        const targets = selectedTargets();
        if (
            state.pending || !state.scan || !state.parserAdapterId || !targets.length
            || !state.selectedGames.size
        ) return;
        state.pending = true;
        state.error = '';
        state.message = '正在冻结输入快照并创建批量队列…';
        render();
        try {
            const payload = {
                root_path: state.scan.root_path,
                parser_adapter_id: state.parserAdapterId,
                target_adapter_ids: targets.map(item => item.id),
                game_keys: [...state.selectedGames],
                concurrency: state.concurrency,
            };
            if (state.throughRound !== null) payload.through_round = state.throughRound;
            const response = await fetch(`${API}/api/drafts/batches`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload),
            });
            state.active = await responseBody(response);
            localStorage.setItem(ACTIVE_STORAGE_KEY, state.active.id);
            state.message = '批次已启动。可在下方查看每个任务的轮次和状态。';
            schedulePoll();
        } catch (error) {
            state.error = errorMessage(error.message);
            state.message = '';
        } finally {
            state.pending = false;
            render();
        }
    }

    async function loadActiveBatch() {
        const batchId = state.active?.id || localStorage.getItem(ACTIVE_STORAGE_KEY);
        if (!batchId) return;
        try {
            const response = await fetch(`${API}/api/drafts/batches/${encodeURIComponent(batchId)}`);
            if (response.status === 404) {
                localStorage.removeItem(ACTIVE_STORAGE_KEY);
                return;
            }
            state.active = await responseBody(response);
            if (TERMINAL_BATCH_STATES.has(state.active.status)) {
                if (typeof loadDrafts === 'function') loadDrafts();
            } else {
                schedulePoll();
            }
        } catch (_) {
            state.error = '无法读取批次进度；稍后会继续重试。';
            schedulePoll();
        }
        render();
    }

    function schedulePoll() {
        if (state.timer) clearTimeout(state.timer);
        if (state.active && TERMINAL_BATCH_STATES.has(state.active.status)) return;
        state.timer = setTimeout(() => {
            state.timer = null;
            loadActiveBatch();
        }, 1500);
    }

    async function cancelBatch() {
        if (!state.active || TERMINAL_BATCH_STATES.has(state.active.status) || state.pending) return;
        state.pending = true;
        render();
        try {
            const response = await fetch(`${API}/api/drafts/batches/${encodeURIComponent(state.active.id)}/cancel`, {
                method: 'POST',
            });
            state.active = await responseBody(response);
            state.message = '已请求停止；正在执行的 Harness 会在安全边界结束。';
            schedulePoll();
        } catch (error) {
            state.error = errorMessage(error.message);
        } finally {
            state.pending = false;
            render();
        }
    }

    function renderAdapterSetup(adapter) {
        const details = element('details', 'authoring-batch-adapter-setup');
        const summary = element(
            'summary', '',
            `${adapter.display_name || adapter.id} · ${adapter.reason || adapter.unavailable_reason_code || '不可用'}`
        );
        details.appendChild(summary);
        const commands = adapter.setup?.install_commands || [];
        if (commands.length) details.appendChild(element('code', '', commands.join('\n')));
        (adapter.setup?.configuration_steps || []).forEach(step => details.appendChild(element('p', '', step)));
        return details;
    }

    function renderGames() {
        const section = element('section', 'authoring-batch-games');
        const heading = element('div', 'authoring-batch-subhead');
        heading.appendChild(element('h4', '', `游戏（${state.selectedGames.size}/${state.scan.games.length}）`));
        const all = element('button', '', state.selectedGames.size === state.scan.games.length ? '全部取消' : '全部选择');
        all.type = 'button';
        all.addEventListener('click', () => {
            state.selectedGames = state.selectedGames.size === state.scan.games.length
                ? new Set()
                : new Set(state.scan.games.map(game => game.game_key));
            render();
        });
        heading.appendChild(all);
        section.appendChild(heading);
        const list = element('div', 'authoring-batch-game-grid');
        state.scan.games.forEach(game => {
            const label = element('label', 'authoring-batch-option');
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.checked = state.selectedGames.has(game.game_key);
            checkbox.addEventListener('change', () => {
                if (checkbox.checked) state.selectedGames.add(game.game_key);
                else state.selectedGames.delete(game.game_key);
                render();
            });
            const copy = element('span');
            copy.append(
                element('strong', '', game.game_key),
                element('small', '', `${game.round_count} 轮 · ${game.payload_file_count} 个附件${game.draft_id ? ' · 已有导入草稿' : ''}`),
            );
            label.append(checkbox, copy);
            list.appendChild(label);
        });
        section.appendChild(list);
        return section;
    }

    function renderHarnesses() {
        const section = element('section', 'authoring-batch-harnesses');
        section.appendChild(element('h4', '', `目标 Harness（${state.targetAdapterIds.size}/10）`));
        const list = element('div', 'authoring-batch-harness-grid');
        state.adapters.filter(item => item.id !== 'folder-draft+local').forEach(adapter => {
            const eligible = adapterEligible(adapter);
            const label = element('label', `authoring-batch-option${eligible ? '' : ' is-unavailable'}`);
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.disabled = !eligible || (!state.targetAdapterIds.has(adapter.id) && state.targetAdapterIds.size >= 10);
            checkbox.checked = state.targetAdapterIds.has(adapter.id);
            checkbox.addEventListener('change', () => {
                if (checkbox.checked) state.targetAdapterIds.add(adapter.id);
                else state.targetAdapterIds.delete(adapter.id);
                render();
            });
            const copy = element('span');
            copy.append(
                element('strong', '', adapter.display_name || adapter.id),
                element('small', '', eligible ? (adapter.version || '可用') : '当前不可用'),
            );
            label.append(checkbox, copy);
            list.appendChild(label);
        });
        section.appendChild(list);
        const unavailable = state.adapters.filter(item => item.kind !== 'built_in' && !adapterEligible(item));
        if (unavailable.length) {
            const setup = element('details', 'authoring-batch-unavailable');
            setup.appendChild(element('summary', '', `查看 ${unavailable.length} 个不可用 Harness 的安装/认证说明`));
            unavailable.forEach(adapter => setup.appendChild(renderAdapterSetup(adapter)));
            section.appendChild(setup);
        }
        return section;
    }

    function renderBatchProgress() {
        if (!state.active) return null;
        const section = element('section', 'authoring-batch-progress');
        section.dataset.ui = 'authoring-batch-progress';
        const header = element('div', 'authoring-batch-progress-head');
        header.append(
            element('h4', '', `批次 ${state.active.id.slice(0, 8)}`),
            element('span', `authoring-batch-status is-${state.active.status}`, STATUS_LABELS[state.active.status] || state.active.status),
        );
        if (!TERMINAL_BATCH_STATES.has(state.active.status)) {
            const cancel = element('button', 'destructive', '停止批次');
            cancel.type = 'button'; cancel.disabled = state.pending; cancel.addEventListener('click', cancelBatch);
            header.appendChild(cancel);
        }
        section.appendChild(header);
        if (state.active.error_code) section.appendChild(element('p', 'draft-error', errorMessage(state.active.error_code)));
        const tableWrap = element('div', 'authoring-batch-table-wrap');
        const table = document.createElement('table');
        const head = document.createElement('thead');
        const headRow = document.createElement('tr');
        ['游戏', 'Harness', '进度', '状态'].forEach(label => headRow.appendChild(element('th', '', label)));
        head.appendChild(headRow); table.appendChild(head);
        const body = document.createElement('tbody');
        state.active.targets.forEach(target => {
            const row = document.createElement('tr');
            row.dataset.status = target.status;
            row.append(
                element('td', '', target.game_key),
                element('td', '', target.adapter_id),
                element('td', '', `${target.current_round}/${target.total_rounds}`),
                element('td', '', target.error_code ? `${STATUS_LABELS[target.status] || target.status} · ${target.error_code === 'codex_upgrade_required' ? errorMessage(target.error_code) : target.error_code}` : (STATUS_LABELS[target.status] || target.status)),
            );
            body.appendChild(row);
        });
        table.appendChild(body); tableWrap.appendChild(table); section.appendChild(tableWrap);
        const terminal = element('section', 'authoring-batch-terminal');
        terminal.dataset.ui = 'authoring-batch-terminal';
        terminal.appendChild(element('div', 'authoring-batch-terminal-title', 'TERMINAL LOG'));
        const output = element('pre', '', (state.active.terminal_log || []).join('\n'));
        terminal.appendChild(output);
        if ((state.active.recovery_steps || []).length) {
            const recovery = element('div', 'authoring-batch-recovery');
            recovery.appendChild(element('strong', '', '怎么修复'));
            const list = document.createElement('ol');
            state.active.recovery_steps.forEach(step => list.appendChild(element('li', '', step)));
            recovery.appendChild(list);
            terminal.appendChild(recovery);
        }
        section.appendChild(terminal);
        return section;
    }

    function render() {
        const host = document.getElementById('authoring-batch-host');
        if (!host) return;
        host.replaceChildren();
        const shell = element('section', `authoring-batch${state.expanded ? ' is-open' : ''}`);
        shell.dataset.ui = 'authoring-batch';
        const toggle = element('button', 'authoring-batch-toggle');
        toggle.type = 'button'; toggle.setAttribute('aria-expanded', String(state.expanded));
        toggle.append(
            element('span', 'authoring-batch-kicker', 'BATCH RUNNER'),
            element('strong', '', '批量导入与构建'),
            element('small', '', state.active
                ? `当前批次：${STATUS_LABELS[state.active.status] || state.active.status}`
                : '扫描游戏目录，选择最多 10 个 Harness 逐轮运行'),
        );
        toggle.addEventListener('click', () => {
            state.expanded = !state.expanded;
            render();
            if (state.expanded) loadAdapters();
        });
        shell.appendChild(toggle);
        if (!state.expanded) {
            host.appendChild(shell);
            return;
        }

        const body = element('div', 'authoring-batch-body');
        const guidance = element('p', 'authoring-batch-guidance', '运行器会复制每个任务的输入文件并按顺序运行。请只使用可信任务，外部 Harness 可能有本机文件和网络访问权限。');
        const sourceRow = element('div', 'authoring-batch-source-row');
        const sourceLabel = element('label');
        sourceLabel.appendChild(element('span', 'field-caption', 'Prompt 根目录'));
        const source = document.createElement('input');
        source.type = 'text'; source.value = state.rootPath; source.placeholder = 'examples/tasks'; source.disabled = state.pending;
        source.addEventListener('input', () => {
            state.rootPath = source.value;
            scan.disabled = state.pending || !state.rootPath.trim();
        });
        sourceLabel.appendChild(source);
        const pick = element('button', '', state.folderPending ? '正在选择…' : '选择文件夹');
        pick.type = 'button'; pick.dataset.ui = 'authoring-batch-folder-picker';
        pick.disabled = state.pending || state.folderPending; pick.addEventListener('click', pickSourceFolder);
        const scan = element('button', 'primary', state.pending ? '处理中…' : '扫描目录');
        scan.type = 'button'; scan.disabled = state.pending || !state.rootPath.trim(); scan.addEventListener('click', scanSources);
        const refresh = element('button', '', '重新检测 Harness');
        refresh.type = 'button'; refresh.disabled = state.adapterPending || state.pending; refresh.addEventListener('click', () => loadAdapters(true));
        sourceRow.append(sourceLabel, pick, scan, refresh);
        body.append(guidance, sourceRow);

        const parserLabel = element('label', 'authoring-batch-parser');
        parserLabel.appendChild(element('span', 'field-caption', '解析方式（默认按文件顺序直接导入）'));
        const parser = document.createElement('select');
        const parserAdapters = state.adapters.filter(item => item.kind !== 'built_in' && adapterEligible(item));
        const passthrough = element('option', '', '直通（每份原文对应一轮）');
        passthrough.value = PASSTHROUGH_PARSER_ID;
        passthrough.selected = state.parserAdapterId === PASSTHROUGH_PARSER_ID;
        parser.appendChild(passthrough);
        if (!parserAdapters.length) parser.appendChild(element('option', '', state.adapterPending ? '正在检测…' : '无可用模型解析器'));
        parserAdapters.forEach(adapter => {
            const option = element('option', '', adapter.display_name || adapter.id);
            option.value = adapter.id; option.selected = adapter.id === state.parserAdapterId; parser.appendChild(option);
        });
        parser.disabled = state.pending;
        parser.addEventListener('change', () => { state.parserAdapterId = parser.value; });
        parserLabel.appendChild(parser); body.appendChild(parserLabel);

        if (state.scan) body.appendChild(renderGames());
        if (state.adapters.length) body.appendChild(renderHarnesses());

        const launchRow = element('div', 'authoring-batch-launch-row');
        const concurrencyLabel = element('label'); concurrencyLabel.appendChild(element('span', 'field-caption', '并发 Harness'));
        const concurrency = document.createElement('input');
        concurrency.type = 'number'; concurrency.min = '1'; concurrency.step = '1'; concurrency.value = String(state.concurrency);
        concurrency.dataset.ui = 'authoring-batch-concurrency';
        concurrency.addEventListener('change', () => {
            const value = Number(concurrency.value);
            if (Number.isInteger(value) && value >= 1) state.concurrency = value;
            else concurrency.value = String(state.concurrency);
        });
        concurrencyLabel.appendChild(concurrency);

        const throughRoundLabel = element('label');
        throughRoundLabel.appendChild(element('span', 'field-caption', '运行至轮次（留空 = 全部）'));
        const throughRound = document.createElement('input');
        throughRound.type = 'number'; throughRound.min = '1'; throughRound.step = '1'; throughRound.placeholder = '全部';
        throughRound.dataset.ui = 'authoring-batch-through-round';
        if (state.throughRound !== null) throughRound.value = String(state.throughRound);
        throughRound.addEventListener('change', () => {
            if (!throughRound.value.trim()) {
                state.throughRound = null;
                return;
            }
            const value = Number(throughRound.value);
            if (Number.isInteger(value) && value >= 1) state.throughRound = value;
            else {
                state.throughRound = null;
                throughRound.value = '';
            }
        });
        throughRoundLabel.appendChild(throughRound);
        const start = element('button', 'primary', state.pending ? '正在创建批次…' : `开始批量构建（${state.selectedGames.size} 游戏 × ${selectedTargets().length} Harness）`);
        start.type = 'button';
        start.disabled = state.pending || !state.scan || !state.parserAdapterId || !state.selectedGames.size || !selectedTargets().length;
        start.addEventListener('click', startBatch);
        launchRow.append(concurrencyLabel, throughRoundLabel, start); body.appendChild(launchRow);

        const status = element('p', state.error ? 'draft-error' : 'authoring-batch-message', state.error || state.message);
        status.dataset.ui = 'authoring-batch-message'; status.setAttribute('aria-live', 'polite'); body.appendChild(status);
        const progress = renderBatchProgress(); if (progress) body.appendChild(progress);
        shell.appendChild(body); host.appendChild(shell);
    }

    render();
    if (localStorage.getItem(ACTIVE_STORAGE_KEY)) loadActiveBatch();
})();
