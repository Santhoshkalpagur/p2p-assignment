// Setup: npm install ws      Run: node receiver.js   (Node 18+)
// Without the Supabase variables it saves messages to punches.jsonl (local test mode).
const fs = require('fs');
const path = require('path');
const { WebSocketServer } = require('ws');
const { SUPABASE_URL, SUPABASE_KEY, DEVICE_SN } = process.env;

const LOG_FILE = path.join(__dirname, 'punches.jsonl');
const EMPLOYEES = require('./employees.json');
const PING_INTERVAL_MS = 20_000;

const nowIST = () =>
    new Date().toLocaleString('sv-SE', { timeZone: 'Asia/Kolkata' });

const log = (...args) => console.log(`[${nowIST()}]`, ...args);

const withNames = msg => ({
    ...msg,
    record: (msg.record || []).map(r => {
        const name = EMPLOYEES[String(Number(r.enrollid))];
        return name ? { ...r, name } : r;
    }),
});

async function save(msg) {
    const enriched = withNames(msg);
    if (!SUPABASE_URL || !SUPABASE_KEY) {
        fs.appendFileSync(LOG_FILE, JSON.stringify(enriched) + '\n');
        return true; // local test: save to file and acknowledge
    }
    const rows = (enriched.record || [])
        .filter(r => Number(r.enrollid) > 0) // skip device/admin events
        .map(r => ({
            device_id: enriched.sn,
            user_code: String(r.enrollid),
            punched_at: r.time.replace(' ', 'T') + '+05:30',
            raw: r,
        }));
    if (!rows.length) return true;
    const res = await fetch(
        `${SUPABASE_URL}/rest/v1/punches?on_conflict=device_id,user_code,punched_at`,
        {
            method: 'POST',
            headers: {
                apikey: SUPABASE_KEY,
                'Content-Type': 'application/json',
                Prefer: 'resolution=ignore-duplicates',
            },
            body: JSON.stringify(rows),
        });
    if (!res.ok) console.error(`[${nowIST()}] Supabase:`, res.status, await res.text());
    return res.ok;
}

const wss = new WebSocketServer({ port: 7792 });
const clientsBySn = new Map();

wss.on('connection', (ws, req) => {
    const addr = req.socket.remoteAddress;
    req.socket.setKeepAlive(true, 15_000);
    ws.isAlive = true;
    log('Connected', addr, req.url);

    let sn;
    const reply = o => {
        if (ws.readyState === ws.OPEN) {
            ws.send(JSON.stringify({ ...o, cloudtime: nowIST() }));
        }
    };

    ws.on('pong', () => {
        ws.isAlive = true;
    });

    ws.on('error', e => console.error(`[${nowIST()}] Socket error (${sn || addr}):`, e.message));

    ws.on('close', (code, reason) => {
        if (sn && clientsBySn.get(sn) === ws) clientsBySn.delete(sn);
        log(`Disconnected (${sn || addr})`, `code=${code}`, reason?.toString() || '');
    });

    ws.on('message', async data => {
        ws.isAlive = true;
        const text = data.toString();
        log(text.slice(0, 1000));
        try {
            const msg = JSON.parse(text);
            if (msg.sn) {
                sn = msg.sn;
                const prev = clientsBySn.get(sn);
                if (prev && prev !== ws) {
                    log(`Replacing stale connection for ${sn}`);
                    prev.terminate();
                }
                clientsBySn.set(sn, ws);
            }
            if (DEVICE_SN && sn !== DEVICE_SN) return ws.close();

            if (msg.cmd === 'reg') {
                reply({ ret: 'reg', result: true, nosenduser: true });
            } else if (msg.cmd === 'sendlog') {
                const ok = await save({ ...msg, sn });
                reply({
                    ret: 'sendlog', result: ok, count: msg.count,
                    logindex: msg.logindex, access: 1
                });
            } else if (msg.cmd === 'senduser') {
                reply({ ret: 'senduser', result: false }); // user templates not stored
            }
        } catch (e) {
            console.error(`[${nowIST()}] Message error:`, e.message);
        }
    });
});

// Keep connections alive and drop half-open sockets quickly
const heartbeat = setInterval(() => {
    for (const ws of wss.clients) {
        if (!ws.isAlive) {
            log('Terminating unresponsive socket');
            ws.terminate();
            continue;
        }
        ws.isAlive = false;
        ws.ping();
    }
}, PING_INTERVAL_MS);

wss.on('close', () => clearInterval(heartbeat));

log('Listening on 7792');