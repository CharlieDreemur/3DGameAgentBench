// Injected only into the isolated preview response; config is server-selected.
const evaluate = async code => {
    const value = (0, eval)(code);
    return await (typeof value === 'function' ? value() : value);
};
const send = payload => parent.postMessage({type: 'arena-progress-state', token: config.token,
    scenario: config.scenario, ...payload}, config.origin);
let prepared = false, loaded = false;
addEventListener('message', async event => {
    if (event.source !== parent || event.origin !== config.origin || event.data?.token !== config.token
        || event.data?.type !== 'arena-progress-inspect' || !loaded) return;
    try { send({status: prepared ? 'ready' : 'installed', current: await evaluate(config.observe)}); }
    catch (error) { send({status: 'error', error: String(error)}); }
});
(async () => {
    try {
        const deadline = performance.now() + 30000;
        while (true) {
            try { if (await evaluate(config.boot)) break; } catch (_) { /* still loading */ }
            if (performance.now() > deadline) throw new Error('游戏未就绪，请重试跳转');
            await new Promise(resolve => setTimeout(resolve, 50));
        }
        const before = JSON.parse(JSON.stringify(await evaluate(config.observe)));
        loaded = true;
        if (!config.auto_prepare) {
            send({status: 'installed', before, after: before, current: before});
            return;
        }
        await evaluate(config.prepare);
        if (await evaluate(config.ready) !== true) throw new Error('目标前置状态校验失败；未计分，请换场景或重试');
        const after = await evaluate(config.observe);
        prepared = true;
        send({status: 'ready', before, after, current: after});
        if (config.resume) {
            const button = document.createElement('button');
            button.id = 'arena-progress-resume';
            button.textContent = '接管游戏 · 点击恢复操作';
            button.style.cssText = 'position:fixed;top:12px;left:12px;z-index:2147483647;padding:12px 18px;background:#15304e;color:white;border:1px solid #8ebfff;border-radius:6px;cursor:pointer';
            button.addEventListener('click', async () => {
                try {
                    // Call BEFORE any await: preserve genuine browser user activation.
                    const value = (0, eval)(config.resume);
                    await (typeof value === 'function' ? value() : value);
                    const deadline = performance.now() + 8000;
                    while (await evaluate(config.running) !== true || (config.pointer_lock_selector &&
                        (!document.pointerLockElement || document.pointerLockElement !== document.querySelector(config.pointer_lock_selector)))) {
                        if (performance.now() > deadline) throw new Error('游戏接管失败，可点击按钮重试');
                        await new Promise(resolve => setTimeout(resolve, 50));
                    }
                    button.remove();
                    send({status: 'playing', current: await evaluate(config.observe)});
                } catch (error) { send({status: 'handoff_error', error: String(error), current: await evaluate(config.observe)}); }
            });
            document.body.append(button);
        }
    } catch (error) { send({status: 'error', error: String(error)}); }
})();
