"""Self-contained RAPTOR Dark Forge Desktop App UI (`CONSOLE_HTML`).

Zero external dependencies, 100% offline, no CDNs or external fonts.
"""
from __future__ import annotations

CONSOLE_HTML: str = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>RAPTOR — Dark Forge Console</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<style>
:root{
  --bg:#0a0c10;
  --surface:#11141b;
  --elevated:#171c26;
  --hover:#1e2533;
  --border:rgba(255,255,255,0.08);
  --border-strong:rgba(255,255,255,0.15);
  --ember:#ff6e1f;
  --ember-2:#ffa13a;
  --ember-dim:rgba(255,110,31,0.14);
  --mint:#34d399;
  --mint-dim:rgba(52,211,153,0.14);
  --sky:#60a5fa;
  --sky-dim:rgba(96,165,250,0.14);
  --amber:#fbbf24;
  --amber-dim:rgba(251,191,36,0.14);
  --crimson:#f87171;
  --crimson-dim:rgba(248,113,113,0.14);
  --text:#f3f4f6;
  --text-2:#9ca3af;
  --text-3:#6b7280;
  --font:system-ui,-apple-system,'Segoe UI',Roboto,Inter,sans-serif;
  --mono:'JetBrains Mono',ui-monospace,'SFMono-Regular',Menlo,Consolas,monospace;
  --radius:10px;
  --radius-sm:7px;
  --rail-w:232px;
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:var(--font);font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased;overflow-x:hidden}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer}
:focus-visible{outline:2px solid var(--ember);outline-offset:2px}
.num,.mono{font-variant-numeric:tabular-nums}
td.num,td.mono{white-space:nowrap}
.mono{font-family:var(--mono);font-size:12.5px}
.muted{color:var(--text-2)}
.dim{color:var(--text-3)}
.ok{color:var(--mint)}
.warn{color:var(--amber)}
.fail{color:var(--crimson)}
.sky{color:var(--sky)}

/* App Shell */
.shell{display:flex;min-height:100vh;width:100%;max-width:100vw;overflow-x:hidden}
.rail{
  width:var(--rail-w);flex-shrink:0;background:var(--surface);
  border-right:1px solid var(--border);display:flex;flex-direction:column;
  position:sticky;top:0;height:100vh;z-index:20;
}
.brand{display:flex;align-items:center;gap:10px;padding:16px 16px 14px;border-bottom:1px solid var(--border)}
.brand img{width:28px;height:28px;border-radius:6px;flex-shrink:0;background:var(--elevated)}
.brand-title{font-weight:800;font-size:15px;letter-spacing:0.06em;color:var(--text);display:flex;align-items:center;gap:7px}
.ver-pill{font-size:11px;font-weight:600;padding:2px 6px;border-radius:999px;background:var(--elevated);border:1px solid var(--border);color:var(--text-2)}
.nav{padding:10px;display:flex;flex-direction:column;gap:4px;flex:1;overflow-y:auto}
.nav-btn{
  display:flex;align-items:center;gap:10px;width:100%;text-align:left;
  padding:9px 11px;border-radius:var(--radius-sm);border:1px solid transparent;
  background:transparent;color:var(--text-2);font-weight:500;font-size:13.5px;
  transition:background .15s,color .15s,border-color .15s;
}
.nav-btn:hover{background:var(--hover);color:var(--text)}
.nav-btn.active{background:var(--ember-dim);color:var(--ember-2);border-color:rgba(255,110,31,0.32);font-weight:600}
.nav-ico{width:17px;height:17px;flex-shrink:0;opacity:0.9}
.rail-foot{padding:12px;border-top:1px solid var(--border);display:flex;flex-direction:column;gap:8px}

/* Workspace */
.workspace{flex:1;min-width:0;display:flex;flex-direction:column;min-height:100vh}
.topbar{
  position:sticky;top:0;z-index:15;background:var(--surface);
  border-bottom:1px solid var(--border);padding:10px 18px;
  display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
}
.topbar-left{display:flex;align-items:center;gap:10px;min-width:0;flex-wrap:wrap}
.topbar-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.view-title{font-size:15px;font-weight:700;letter-spacing:-0.01em}

/* Pills & Badges */
.pill{
  display:inline-flex;align-items:center;gap:6px;padding:4px 10px;
  border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--border);
  background:var(--elevated);color:var(--text-2);white-space:nowrap;
}
.pill .dot{width:7px;height:7px;border-radius:50%;background:var(--text-3)}
.pill.live{border-color:rgba(52,211,153,0.35);background:var(--mint-dim);color:var(--mint)}
.pill.live .dot{background:var(--mint)}
.pill.offline{border-color:var(--border);color:var(--text-2)}
.pill.ember{border-color:rgba(255,110,31,0.35);background:var(--ember-dim);color:var(--ember-2)}
.pill.sky{border-color:rgba(96,165,250,0.35);background:var(--sky-dim);color:var(--sky)}
.pill.warn{border-color:rgba(251,191,36,0.35);background:var(--amber-dim);color:var(--amber)}
.pill.fail{border-color:rgba(248,113,113,0.35);background:var(--crimson-dim);color:var(--crimson)}

/* Buttons & Inputs */
.btn{
  display:inline-flex;align-items:center;justify-content:center;gap:6px;
  padding:7px 13px;border-radius:var(--radius-sm);font-size:13px;font-weight:600;
  border:1px solid var(--border-strong);background:var(--elevated);color:var(--text);
  transition:background .15s,border-color .15s,opacity .15s;white-space:nowrap;
}
.btn:hover:not(:disabled){background:var(--hover);border-color:rgba(255,255,255,0.24)}
.btn:disabled{opacity:0.48;cursor:not-allowed}
.btn.primary{background:var(--ember);border-color:var(--ember);color:#0a0c10}
.btn.primary:hover:not(:disabled){background:var(--ember-2);border-color:var(--ember-2)}
.btn.mint{background:var(--mint-dim);border-color:rgba(52,211,153,0.4);color:var(--mint)}
.btn.mint:hover:not(:disabled){background:rgba(52,211,153,0.22)}
.btn.danger{background:var(--crimson-dim);border-color:rgba(248,113,113,0.4);color:var(--crimson)}
.btn.danger:hover:not(:disabled){background:rgba(248,113,113,0.22)}
.btn.sm{padding:4px 9px;font-size:12px}
.btn.ghost{background:transparent;border-color:var(--border)}

.inp,.sel,textarea{
  background:var(--elevated);border:1px solid var(--border);border-radius:var(--radius-sm);
  color:var(--text);padding:7px 10px;font-size:13px;outline:none;
  transition:border-color .15s;
}
.inp:focus,.sel:focus,textarea:focus{border-color:var(--ember)}
.sel{padding-right:24px}

/* Content Views */
.main{flex:1;padding:18px;max-width:1380px;width:100%;margin:0 auto}
.view{display:none;flex-direction:column;gap:14px}
.view.active{display:flex}

/* Cards & Grids */
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:15px}
.card-hd{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;flex-wrap:wrap}
.card-title{font-size:14px;font-weight:700;display:flex;align-items:center;gap:8px}
.grid-2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.grid-3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.grid-4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.stat-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:13px 15px;display:flex;flex-direction:column;gap:5px}
.stat-label{font-size:11.5px;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-3);font-weight:600}
.stat-val{font-size:20px;font-weight:700;letter-spacing:-0.02em}
.bar-track{height:7px;background:var(--elevated);border-radius:999px;overflow:hidden;border:1px solid var(--border)}
.bar-fill{height:100%;background:var(--ember);border-radius:999px;transition:width .2s}
.bar-fill.mint{background:var(--mint)}
.bar-fill.sky{background:var(--sky)}
.bar-fill.warn{background:var(--amber)}
.bar-fill.fail{background:var(--crimson)}

/* Chips / Segmented Controls */
.chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.chip{
  padding:5px 11px;border-radius:999px;font-size:12.5px;font-weight:600;
  background:var(--elevated);border:1px solid var(--border);color:var(--text-2);
  transition:background .15s,color .15s,border-color .15s;
}
.chip:hover{background:var(--hover);color:var(--text)}
.chip.active{background:var(--ember-dim);border-color:var(--ember);color:var(--ember-2)}

/* Chat View */
.chat-wrap{display:flex;flex-direction:column;height:calc(100vh - 96px);min-height:460px;gap:12px}
.chat-toolbar{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:10px 12px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;
}
.ctrl-grp{display:flex;align-items:center;gap:6px}
.ctrl-lbl{font-size:11.5px;color:var(--text-3);font-weight:600;text-transform:uppercase;letter-spacing:0.04em}
.chat-stream{
  flex:1;overflow-y:auto;background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);padding:16px;display:flex;flex-direction:column;gap:14px;
}
.msg{display:flex;flex-direction:column;gap:6px;max-width:88%;padding:12px 14px;border-radius:var(--radius);border:1px solid var(--border)}
.msg.user{align-self:flex-end;background:var(--elevated);border-color:rgba(255,110,31,0.28)}
.msg.assistant{align-self:flex-start;background:#0e1118;border-color:var(--border)}
.msg.system{align-self:center;background:var(--crimson-dim);border-color:rgba(248,113,113,0.35);max-width:100%}
.msg-hd{display:flex;align-items:center;justify-content:space-between;gap:12px;font-size:11.5px;color:var(--text-3)}
.msg-role{font-weight:700;text-transform:uppercase;letter-spacing:0.05em}
.msg.user .msg-role{color:var(--ember-2)}
.msg.assistant .msg-role{color:var(--mint)}
.msg-body{font-size:13.8px;line-height:1.6;word-break:break-word}
.msg-body pre{background:var(--bg);border:1px solid var(--border);border-radius:var(--radius-sm);padding:10px 12px;overflow-x:auto;margin:8px 0;font-family:var(--mono);font-size:12.5px}
.msg-body code{background:var(--elevated);padding:1px 5px;border-radius:4px;font-family:var(--mono);font-size:12.5px}
.msg-body pre code{background:none;padding:0}
.msg-body p{margin:4px 0}
.msg-body ul{padding-left:18px;margin:4px 0}
.msg-actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:2px}
.teach-box{margin-top:8px;padding:10px;border-radius:var(--radius-sm);background:var(--elevated);border:1px solid var(--border);display:flex;flex-direction:column;gap:8px}
.composer{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:10px 12px;display:flex;flex-direction:column;gap:8px;
}
.composer-row{display:flex;gap:8px;align-items:flex-end}
.composer textarea{flex:1;min-height:46px;max-height:180px;resize:vertical}

/* Tables & Lists */
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:var(--radius-sm)}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--border);vertical-align:middle}
th{font-size:11.5px;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-3);background:var(--elevated);font-weight:700}
tr:last-child td{border-bottom:none}
tbody tr:hover{background:rgba(255,255,255,0.02)}
.score-wrap{display:flex;align-items:center;gap:8px;min-width:96px}
.score-bar{flex:1;height:6px;background:var(--elevated);border-radius:999px;overflow:hidden}
.score-fill{height:100%;border-radius:999px}
.list-stack{display:flex;flex-direction:column;gap:8px}
.row-item{
  display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
  padding:10px 12px;background:var(--elevated);border:1px solid var(--border);border-radius:var(--radius-sm);
}
.code-box{
  background:var(--bg);border:1px solid var(--border);border-radius:var(--radius-sm);
  padding:12px;font-family:var(--mono);font-size:12.5px;white-space:pre-wrap;
  word-break:break-word;max-height:340px;overflow:auto;
}
.empty{padding:24px;text-align:center;color:var(--text-3);border:1px dashed var(--border);border-radius:var(--radius-sm)}

/* Mobile <= 768px */
@media (max-width:768px){
  .rail{
    position:fixed;bottom:0;left:0;right:0;top:auto;width:100%;height:auto;
    flex-direction:row;border-right:none;border-top:1px solid var(--border);z-index:40;
  }
  .brand,.rail-foot{display:none}
  .nav{flex-direction:row;padding:6px;gap:4px;overflow-x:auto;justify-content:space-between}
  .nav-btn{flex-direction:column;gap:3px;padding:6px 8px;font-size:10.5px;justify-content:center;text-align:center;min-width:58px}
  .main{padding:12px 12px 116px}
  .grid-2,.grid-3,.grid-4{grid-template-columns:1fr}
  .chat-wrap{height:calc(100vh - 200px);height:calc(100dvh - 200px)}
  .msg{max-width:96%}
  .topbar{padding:10px 12px}
}
@media (prefers-reduced-motion:reduce){
  *{transition:none !important;animation:none !important}
}

/* Command Palette (Ctrl+K / Cmd+K) */
.cmdk-overlay{
  position:fixed;inset:0;z-index:100;background:rgba(6,8,12,0.72);
  backdrop-filter:blur(6px);display:flex;align-items:flex-start;justify-content:center;
  padding:12vh 16px 16px;
}
.cmdk-modal{
  width:100%;max-width:560px;background:var(--surface);border:1px solid var(--border-strong);
  border-radius:var(--radius);box-shadow:0 24px 64px rgba(0,0,0,0.65);overflow:hidden;
  display:flex;flex-direction:column;
}
.cmdk-head{display:flex;align-items:center;gap:10px;padding:12px 14px;border-bottom:1px solid var(--border)}
.cmdk-head input{
  flex:1;background:transparent;border:none;outline:none;color:var(--text);font-size:14.5px;
}
.cmdk-kbd{
  font-family:var(--mono);font-size:11px;padding:2px 6px;border-radius:4px;
  background:var(--elevated);border:1px solid var(--border);color:var(--text-3);
}
.cmdk-list{max-height:340px;overflow-y:auto;padding:6px;display:flex;flex-direction:column;gap:2px}
.cmdk-item{
  display:flex;align-items:center;justify-content:space-between;gap:10px;width:100%;text-align:left;
  padding:9px 11px;border-radius:var(--radius-sm);border:1px solid transparent;
  background:transparent;color:var(--text-2);font-size:13.5px;
}
.cmdk-item:hover,.cmdk-item.active{background:var(--ember-dim);border-color:rgba(255,110,31,0.3);color:var(--text)}
.cmdk-item-sub{font-size:11.5px;color:var(--text-3)}
</style>
</head>
<body>
<div class="shell">
  <aside class="rail" aria-label="Primary Navigation">
    <div class="brand">
      <img src="/logo.svg" alt="RAPTOR skull emblem">
      <div>
        <div class="brand-title">RAPTOR <span id="ver" class="ver-pill num">v—</span></div>
        <div class="dim" style="font-size:11px">Local inference, evolved.</div>
      </div>
    </div>
    <nav class="nav" id="navRail">
      <button class="nav-btn active" data-view="chat" aria-current="page">
        <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        <span>Chat &amp; Agent</span>
      </button>
      <button class="nav-btn" data-view="models">
        <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="6" rx="2"/><rect x="3" y="14" width="18" height="6" rx="2"/></svg>
        <span>My Models &amp; PC</span>
      </button>
      <button class="nav-btn" data-view="store">
        <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        <span>Model Store</span>
      </button>
      <button class="nav-btn" data-view="learn">
        <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2a7 7 0 0 1 7 7c0 2.5-1.3 4.7-3.3 6l-.7.5V18H9v-2.5l-.7-.5A7 7 0 0 1 12 2z"/><path d="M9 21h6"/></svg>
        <span>Self-Learning</span>
      </button>
      <button class="nav-btn" data-view="connect">
        <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
        <span>Connect &amp; Tools</span>
      </button>
      <button class="nav-btn" data-view="system">
        <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
        <span>Engine &amp; System</span>
      </button>
    </nav>
    <div class="rail-foot">
      <button id="quitBtn" class="btn ghost sm" type="button" aria-label="Quit RAPTOR Desktop App">Quit App</button>
    </div>
  </aside>

  <div class="workspace">
    <header class="topbar">
      <div class="topbar-left">
        <span id="viewTitle" class="view-title">Chat &amp; Agent</span>
        <span id="srvPill" class="pill offline"><span class="dot"></span><span id="srvPillText">Server Stopped</span></span>
      </div>
      <div class="topbar-right">
        <button id="cmdkBtn" class="btn ghost sm" type="button" title="Command Palette (Ctrl+K)" aria-label="Open Command Palette">⌘K</button>
        <span id="topVramPill" class="pill num">VRAM —</span>
        <button id="updateBadge" class="btn sm primary" type="button" style="display:none" aria-label="Install RAPTOR update">Update</button>
      </div>
    </header>

    <main class="main">
      <!-- VIEW 1: CHAT & AGENT -->
      <section id="view-chat" class="view active" aria-label="Chat and Agent">
        <div class="chat-wrap">
          <div class="chat-toolbar">
            <div class="ctrl-grp" style="flex:1;min-width:200px">
              <label class="ctrl-lbl" for="chatModelSel">Model</label>
              <select id="chatModelSel" class="sel" style="flex:1;min-width:150px" aria-label="Active model"></select>
              <button id="chatSrvBtn" class="btn sm primary" type="button">Start Server</button>
            </div>
            <div class="ctrl-grp">
              <label class="ctrl-lbl" for="chatMode">Mode</label>
              <select id="chatMode" class="sel" aria-label="Agent mode">
                <option value="chat">chat</option>
                <option value="code">code</option>
                <option value="reason">reason</option>
              </select>
            </div>
            <div class="ctrl-grp">
              <label class="ctrl-lbl" for="chatVerify">Verify</label>
              <select id="chatVerify" class="sel" aria-label="Verification mode">
                <option value="none">none</option>
                <option value="code">code</option>
                <option value="json">json</option>
                <option value="self-consistency">self-consistency</option>
              </select>
            </div>
            <div class="ctrl-grp">
              <label class="ctrl-lbl" for="chatTools">Tools</label>
              <select id="chatTools" class="sel" aria-label="Tools profile">
                <option value="smart" selected>smart (Files + Web)</option>
                <option value="dev">dev</option>
                <option value="web">web</option>
                <option value="safe">safe</option>
                <option value="off">off</option>
              </select>
            </div>
            <span id="chatPerfPill" class="pill ember num">0.0 tok/s · VRAM —</span>
          </div>

          <div id="chatStream" class="chat-stream" aria-live="polite">
            <div class="empty">
              <div style="font-weight:700;color:var(--text);margin-bottom:4px">RAPTOR Dark Forge Ready</div>
              <div>Select a local GGUF model and click <b>Start Server</b>, or send a prompt once running.</div>
            </div>
          </div>

          <div class="composer">
            <div class="chips" id="promptChips">
              <button class="chip" type="button" data-prompt="Summarize my current project and suggest next steps.">Summarize project</button>
              <button class="chip" type="button" data-prompt="Write clean, tested Python code for a CLI parser.">Write Python CLI</button>
              <button class="chip" type="button" data-prompt="Review this logic for edge cases and bugs:">Debug &amp; Review</button>
              <button class="chip" type="button" data-prompt="Return strict JSON with keys: summary, risks, next_actions.">Strict JSON</button>
            </div>
            <div class="composer-row">
              <textarea id="chatInput" placeholder="Ask RAPTOR… (Enter to send, Shift+Enter for newline)" aria-label="Chat prompt"></textarea>
              <button id="chatClearBtn" class="btn" type="button" aria-label="Clear conversation">Clear</button>
              <button id="chatStopBtn" class="btn danger" type="button" style="display:none" aria-label="Stop generation">Stop</button>
              <button id="chatSendBtn" class="btn primary" type="button" aria-label="Send prompt">Send</button>
            </div>
          </div>
        </div>
      </section>

      <!-- VIEW 2: MY MODELS & PC -->
      <section id="view-models" class="view" aria-label="My Models and PC">
        <div class="grid-4" id="pcStrip">
          <div class="stat-card">
            <div class="stat-label">GPU &amp; VRAM</div>
            <div id="pcGpuName" class="stat-val num" style="font-size:15px">—</div>
            <div class="bar-track"><div id="pcVramBar" class="bar-fill sky" style="width:0%"></div></div>
            <div id="pcVramMeta" class="muted num" style="font-size:12px">—</div>
          </div>
          <div class="stat-card">
            <div class="stat-label" style="display:flex;justify-content:space-between;align-items:center">
              <span>System RAM</span>
              <button id="cleanRamBtn" class="btn sm mint" type="button">Clean RAM</button>
            </div>
            <div id="pcRamVal" class="stat-val num">—</div>
            <div class="bar-track"><div id="pcRamBar" class="bar-fill mint" style="width:0%"></div></div>
            <div id="pcRamMeta" class="muted num" style="font-size:12px">—</div>
          </div>
          <div class="stat-card">
            <div class="stat-label">CPU &amp; Compute</div>
            <div id="pcCpuVal" class="stat-val num" style="font-size:15px">—</div>
            <div id="pcCpuMeta" class="muted num" style="font-size:12px">—</div>
          </div>
          <div class="stat-card">
            <div class="stat-label">Storage &amp; Models</div>
            <div id="pcDiskVal" class="stat-val num">—</div>
            <div id="pcDiskMeta" class="muted num" style="font-size:12px">—</div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title">Local Models <span id="mcount" class="pill num">0</span></div>
            <div class="chips">
              <input id="modelSearch" class="inp" type="search" placeholder="Filter models…" aria-label="Filter local models">
              <select id="ctxsel" class="sel" aria-label="Context length">
                <option value="4096">4K ctx</option>
                <option value="8192" selected>8K ctx</option>
                <option value="16384">16K ctx</option>
                <option value="32768">32K ctx</option>
              </select>
              <select id="kvsel" class="sel" aria-label="KV cache quantization">
                <option value="f16">KV f16</option>
                <option value="q8" selected>KV q8</option>
                <option value="q4">KV q4</option>
              </select>
              <button id="scanBtn" class="btn primary" type="button">Scan Full PC</button>
              <button id="benchModelsBtn" class="btn" type="button">Benchmark</button>
              <button id="discoverBtn" class="btn" type="button">Import Ollama / LM Studio / HF</button>
            </div>
          </div>
          <div id="importBox" class="list-stack" style="display:none;margin-bottom:12px"></div>
          <div id="modelsStatus" class="muted" style="font-size:12.5px;margin-bottom:8px"></div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Fit Score</th>
                  <th>Model</th>
                  <th>Size</th>
                  <th>Speed &amp; Purpose</th>
                  <th>Placement</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody id="mbody">
                <tr><td colspan="6" class="muted">Loading local models…</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 3: MODEL STORE (HUGGING FACE) -->
      <section id="view-store" class="view" aria-label="Model Store">
        <div id="dlStrip" class="card" style="display:none">
          <div class="card-hd"><div class="card-title">Active Downloads</div></div>
          <div id="dlList" class="list-stack"></div>
        </div>
        <div class="card">
          <div class="card-hd">
            <div class="card-title">Hugging Face Model Store <span id="hfdev" class="muted num" style="font-size:12px;font-weight:500"></span></div>
            <div class="chips" id="hfCensToggle" role="group" aria-label="Model style filter">
              <button class="chip active" type="button" data-cens="">All Styles</button>
              <button class="chip" type="button" data-cens="censored">Standard</button>
              <button class="chip" type="button" data-cens="uncensored">Uncensored</button>
            </div>
          </div>
          <div class="chips" id="hfCatPills" style="margin-bottom:12px" role="group" aria-label="Model category filter">
            <button class="chip active" type="button" data-cat="">All</button>
            <button class="chip" type="button" data-cat="llm">General Chat</button>
            <button class="chip" type="button" data-cat="coding">Coding &amp; Agentic</button>
            <button class="chip" type="button" data-cat="reasoning">Deep Thinking</button>
            <button class="chip" type="button" data-cat="vision">Vision</button>
            <button class="chip" type="button" data-cat="embedding">Embeddings</button>
          </div>
          <div class="chips" style="margin-bottom:10px">
            <input id="hfq" class="inp" style="flex:1;min-width:200px" type="search" placeholder="Search Hugging Face GGUF models (e.g. qwen, llama, deepseek)…" aria-label="Search Hugging Face">
            <label style="display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:var(--text-2)">
              <input id="hfcompat" type="checkbox" checked> Compatible with my PC only
            </label>
            <button id="hfSearchBtn" class="btn primary" type="button">Search</button>
          </div>
          <div id="hfmsg" class="muted" style="font-size:12.5px;margin-bottom:8px"></div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>PC Fit</th>
                  <th>Style</th>
                  <th>Repository</th>
                  <th>Est. Size</th>
                  <th>Verdict</th>
                  <th>Download</th>
                </tr>
              </thead>
              <tbody id="hfbody">
                <tr><td colspan="6" class="muted">Pick a category or search to browse compatible GGUF models.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 4: SELF-LEARNING -->
      <section id="view-learn" class="view" aria-label="Self Learning">
        <div class="grid-4">
          <div class="stat-card"><div class="stat-label">Playbook Version</div><div id="lrnVer" class="stat-val num">—</div></div>
          <div class="stat-card"><div class="stat-label">Smart Rate</div><div id="lrnRate" class="stat-val num">—</div></div>
          <div class="stat-card"><div class="stat-label">Playbook Rules</div><div id="lrnSkillsCount" class="stat-val num">—</div></div>
          <div class="stat-card"><div class="stat-label">Fine-Tune Adapters</div><div id="trnAdapters" class="stat-val num">—</div></div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title">Self-Learning &amp; Auto Fine-Tune</div>
            <div class="chips">
              <button id="reflectBtn" class="btn primary" type="button">Reflect on Mistakes</button>
              <button id="autoTrainDryBtn" class="btn" type="button">Dry-Run Fine-Tune</button>
              <button id="autoTrainBtn" class="btn mint" type="button">Auto Fine-Tune</button>
            </div>
          </div>
          <div class="chips" style="margin-bottom:10px;gap:8px">
            <input id="researchTopic" class="inp" type="text" placeholder="Learn from Internet (2026 Web Research) — e.g. Python 3.13, llama.cpp Q4_K_M..." style="flex:1;min-width:220px" aria-label="Learn from Internet (2026 Web Research)">
            <button id="researchBtn" class="btn primary" type="button">Learn from Internet (2026 Web Research)</button>
          </div>
          <div id="learnMsg" class="muted" style="font-size:12.5px"></div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-hd"><div class="card-title">Playbook Rules</div></div>
            <div id="playbookList" class="list-stack"><div class="empty">Loading playbook…</div></div>
          </div>
          <div class="card">
            <div class="card-hd"><div class="card-title">Logged Mistakes</div></div>
            <div id="mistakesList" class="list-stack"><div class="empty">No mistakes logged yet.</div></div>
          </div>
        </div>
      </section>

      <!-- VIEW 5: CONNECT & TOOLS -->
      <section id="view-connect" class="view" aria-label="Connect and Tools">
        <div class="card">
          <div class="card-hd">
            <div class="card-title">Connect Any Agent / Harness</div>
            <div class="chips">
              <button id="copyConnBtn" class="btn" type="button">Copy Config</button>
              <button id="applyConnBtn" class="btn primary" type="button">1-Click Apply</button>
            </div>
          </div>
          <div class="chips" id="connTargets" style="margin-bottom:12px">
            <button class="chip active" type="button" data-conn="hermes">Hermes Agent</button>
            <button class="chip" type="button" data-conn="claude-code">Claude Code</button>
            <button class="chip" type="button" data-conn="codex">Codex / Colix</button>
            <button class="chip" type="button" data-conn="cline">Cline</button>
            <button class="chip" type="button" data-conn="roo-code">Roo Code</button>
            <button class="chip" type="button" data-conn="continue">Continue</button>
            <button class="chip" type="button" data-conn="opencode">OpenCode</button>
            <button class="chip" type="button" data-conn="openai">OpenAI</button>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
            <span id="connPath" class="mono muted">—</span>
            <span id="connMsg" style="font-size:12.5px"></span>
          </div>
          <pre id="connPreview" class="code-box">Loading connection preview…</pre>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title">Built-in Tools &amp; MCP Tester</div>
            <button id="runToolBtn" class="btn primary" type="button">Test Tool</button>
          </div>
          <div class="grid-2" style="margin-bottom:10px">
            <div style="display:flex;flex-direction:column;gap:8px">
              <label class="ctrl-lbl" for="toolSel">Tool</label>
              <select id="toolSel" class="sel" aria-label="Select built-in tool"></select>
              <div id="toolDesc" class="muted" style="font-size:12.5px">—</div>
              <label style="display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:var(--text-2)">
                <input id="toolExec" type="checkbox"> Allow shell/exec (`allow_exec`)
              </label>
            </div>
            <div style="display:flex;flex-direction:column;gap:8px">
              <label class="ctrl-lbl" for="toolArgs">JSON Arguments</label>
              <textarea id="toolArgs" class="mono" style="min-height:84px">{}</textarea>
            </div>
          </div>
          <pre id="toolOut" class="code-box" style="max-height:220px">Select a tool and click Test Tool.</pre>
        </div>
      </section>

      <!-- VIEW 6: ENGINE & SYSTEM -->
      <section id="view-system" class="view" aria-label="Engine and System">
        <div class="grid-2">
          <div class="card">
            <div class="card-hd"><div class="card-title">Inference Engine (llama.cpp)</div></div>
            <p class="muted" style="font-size:13px;margin-bottom:10px">Install or update the local inference engine optimized for your GPU or CPU.</p>
            <div class="chips" style="margin-bottom:10px">
              <select id="engBackend" class="sel" aria-label="Engine backend">
                <option value="auto" selected>Auto-detect (Recommended)</option>
                <option value="cuda">NVIDIA CUDA</option>
                <option value="vulkan">Vulkan GPU</option>
                <option value="cpu">CPU Only</option>
              </select>
              <button id="installEngBtn" class="btn primary" type="button">1-Click Install Engine</button>
              <button id="benchSysBtn" class="btn" type="button">Benchmark</button>
            </div>
            <div id="engMsg" class="muted" style="font-size:12.5px"></div>
            <div id="benchMsg" class="muted num" style="font-size:12.5px;margin-top:6px"></div>
          </div>

          <div class="card">
            <div class="card-hd"><div class="card-title">Turbo Optimizer</div></div>
            <p class="muted" style="font-size:13px;margin-bottom:10px">Apply tuned GPU offload, flash attention, and KV-cache defaults to RAPTOR.</p>
            <div class="chips" style="margin-bottom:10px">
              <select id="turbosel" class="sel" aria-label="Turbo profile">
                <option value="auto" selected>auto (Balanced)</option>
                <option value="speed">speed (Max tok/s)</option>
                <option value="smart">smart (Higher precision)</option>
                <option value="max-ctx">max-ctx (Long context)</option>
              </select>
              <label style="display:inline-flex;align-items:center;gap:6px;font-size:12.5px">
                <input id="facheck" type="checkbox" checked> Flash Attn
              </label>
              <select id="kvlaunchsel" class="sel" aria-label="KV cache quant">
                <option value="q8" selected>KV: q8</option>
                <option value="q8_q4">KV: q8_q4</option>
                <option value="q4">KV: q4</option>
                <option value="f16">KV: f16</option>
              </select>
              <input id="draftinp" type="text" placeholder="Optional draft path" style="min-width:215px" aria-label="Draft model path">
              <button id="applyTurboBtn" class="btn primary" type="button">Apply Turbo Profile</button>
            </div>
            <div id="turboMsg" class="muted" style="font-size:12.5px"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-hd">
              <div class="card-title">PC Health Doctor</div>
              <div class="chips">
                <button id="docQuickBtn" class="btn sm" type="button">Quick Check</button>
                <button id="docFullBtn" class="btn sm primary" type="button">Full Check</button>
              </div>
            </div>
            <div id="docsum" style="font-size:12.5px;margin-bottom:10px" class="muted">Click Quick Check to inspect your system.</div>
            <div id="doc" class="list-stack"></div>
          </div>

          <div class="card">
            <div class="card-hd">
              <div class="card-title">App Update</div>
              <div class="chips">
                <button id="chkUpdBtn" class="btn sm" type="button">Check Now</button>
                <button id="appUpdBtn" class="btn sm primary" type="button">Apply Update</button>
              </div>
            </div>
            <div id="updBox" class="muted" style="font-size:13px">Checking update status…</div>
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<div id="cmdkOverlay" class="cmdk-overlay" role="dialog" aria-modal="true" aria-label="Command Palette" style="display:none">
  <div class="cmdk-modal">
    <div class="cmdk-head">
      <span class="dim" style="font-size:15px">⌘</span>
      <input id="cmdkInput" type="text" placeholder="Type a command, view, or model…" autocomplete="off" aria-label="Command Palette Search">
      <span class="cmdk-kbd">ESC</span>
    </div>
    <div id="cmdkList" class="cmdk-list"></div>
  </div>
</div>

<script>
(function(){
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
  const VIEW_ORDER = ['chat','models','store','learn','connect','system'];
  const STATE = {
    view: 'chat',
    models: [],
    serverRunning: false,
    activeModel: null,
    chat: [],
    hfCat: '',
    hfCens: '',
    connTarget: 'hermes',
    tools: [],
    dlTimer: null,
    statusTimer: null,
    chatAbort: null,
    streaming: false,
    vramTxt: '—',
    cmdkIdx: 0,
  };

  async function api(url, opts){
    const r = await fetch(url, opts);
    let data = {};
    try { data = await r.json(); } catch(_) { data = {}; }
    if(!r.ok){
      const err = new Error(data.error || data.why || ('HTTP ' + r.status));
      err.status = r.status;
      throw err;
    }
    return data;
  }

  function switchView(name){
    STATE.view = name;
    document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + name));
    document.querySelectorAll('#navRail .nav-btn').forEach(b => {
      const on = b.dataset.view === name;
      b.classList.toggle('active', on);
      if(on) b.setAttribute('aria-current','page'); else b.removeAttribute('aria-current');
    });
    const titles = {
      chat:'Chat & Agent', models:'My Models & PC', store:'Model Store',
      learn:'Self-Learning', connect:'Connect & Tools', system:'Engine & System'
    };
    $('viewTitle').textContent = titles[name] || 'RAPTOR';
    if(name === 'models') loadModels();
    if(name === 'store'){ searchHF(); pollDownloads(); }
    if(name === 'learn') loadLearn();
    if(name === 'connect'){ loadConnect(STATE.connTarget); loadTools(); }
    if(name === 'system'){ runDoctor(true); checkUpdate(false); }
  }

  $('navRail').addEventListener('click', e => {
    const btn = e.target.closest('.nav-btn');
    if(btn && btn.dataset.view) switchView(btn.dataset.view);
  });

  function scoreBar(score){
    const s = Math.max(0, Math.min(100, Number(score) || 0));
    const col = s >= 75 ? 'var(--mint)' : s >= 50 ? 'var(--sky)' : s >= 30 ? 'var(--amber)' : 'var(--crimson)';
    return `<div class="score-wrap"><div class="score-bar"><div class="score-fill" style="width:${s}%;background:${col}"></div></div><span class="mono" style="font-weight:700">${s}</span></div>`;
  }

  function renderMd(raw){
    const text = String(raw || '');
    const parts = text.split(/(```[\s\S]*?```)/g);
    return parts.map(part => {
      if(part.startsWith('```') && part.endsWith('```')){
        const inner = part.slice(3, -3).replace(/^[a-zA-Z0-9_-]+\n/, '');
        return `<pre><code>${esc(inner)}</code></pre>`;
      }
      let h = esc(part);
      h = h.replace(/`([^`\n]+)`/g, '<code>$1</code>');
      h = h.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
      h = h.replace(/\n/g, '<br>');
      return `<p>${h}</p>`;
    }).join('');
  }

  /* ---- STATUS ---- */
  async function loadStatus(){
    try{
      const s = await api('/api/status');
      $('ver').textContent = 'v' + (s.version || '—');
      const h = s.hardware || {};
      const mem = s.memory || {};
      const srv = s.server || {};
      STATE.serverRunning = Boolean(srv.running);
      STATE.activeModel = srv.model || null;

      const vTot = h.vram_mb ? (h.vram_mb/1024).toFixed(1) : null;
      const vFree = h.gpu_free_mb != null ? (h.gpu_free_mb/1024).toFixed(1) : null;
      const vTxt = vTot ? (vFree ? `${vFree}/${vTot} GB` : `${vTot} GB`) : 'CPU';
      STATE.vramTxt = vTxt;
      $('topVramPill').textContent = 'VRAM ' + vTxt;

      const pill = $('srvPill');
      if(srv.running){
        pill.className = 'pill live';
        const mName = String(srv.model || 'Model').split(/[\\/]/).pop();
        $('srvPillText').textContent = 'Running · ' + mName;
        $('chatSrvBtn').textContent = 'Stop Server';
        $('chatSrvBtn').className = 'btn sm danger';
      } else {
        pill.className = 'pill offline';
        $('srvPillText').textContent = 'Server Stopped';
        $('chatSrvBtn').textContent = 'Start Server';
        $('chatSrvBtn').className = 'btn sm primary';
      }
      if(!STATE.streaming){
        const tps = srv.tok_s != null ? Number(srv.tok_s).toFixed(1) : '0.0';
        $('chatPerfPill').textContent = `${tps} tok/s · VRAM ${vTxt}`;
      }

      // PC Strip
      $('pcGpuName').textContent = h.gpu || 'CPU Only';
      if(h.vram_mb){
        const usedPct = h.gpu_free_mb != null ? Math.max(0, Math.min(100, Math.round((1 - h.gpu_free_mb / h.vram_mb)*100))) : 0;
        $('pcVramBar').style.width = usedPct + '%';
        $('pcVramMeta').textContent = `${vTxt} free · ${h.gpu_driver || 'driver ok'}`;
      } else {
        $('pcVramBar').style.width = '0%';
        $('pcVramMeta').textContent = 'No discrete GPU detected';
      }
      const rTot = Number(mem.total || h.ram_total_mb || 0);
      const rAvail = Number(mem.avail || h.ram_available_mb || 0);
      const rUsedPct = rTot > 0 ? Math.max(0, Math.min(100, Math.round(((rTot - rAvail)/rTot)*100))) : 0;
      $('pcRamVal').textContent = rTot ? `${(rAvail/1024).toFixed(1)} / ${(rTot/1024).toFixed(1)} GB` : '—';
      $('pcRamBar').style.width = rUsedPct + '%';
      $('pcRamMeta').textContent = `${rUsedPct}% used · ${rAvail} MiB free`;
      $('pcCpuVal').textContent = h.cpu || '—';
      $('pcCpuMeta').textContent = `${h.threads || '?'} threads · AVX2 ${h.avx2 ? 'yes' : 'no'}`;
      const mc = (s.models && s.models.count) || 0;
      const mg = (s.models && s.models.total_gib) || 0;
      $('pcDiskVal').textContent = h.disk_free_gb != null ? `${Number(h.disk_free_gb).toFixed(0)} GB free` : '—';
      $('pcDiskMeta').textContent = `${mc} models (${mg} GiB) · ${h.disk_kind || 'disk'}`;
    } catch(_){}
  }

  /* ---- MODELS & PC ---- */
  async function loadModels(){
    try{
      const ctx = $('ctxsel').value || '8192';
      const kv = $('kvsel').value || 'q8';
      const d = await api(`/api/models?ctx=${encodeURIComponent(ctx)}&kv=${encodeURIComponent(kv)}`);
      STATE.models = d.models || [];
      $('mcount').textContent = String(d.count ?? STATE.models.length);
      populateChatModels();
      renderModels();
    } catch(e){
      $('mbody').innerHTML = `<tr><td colspan="6" class="fail">${esc(e.message)}</td></tr>`;
    }
  }

  function populateChatModels(){
    const sel = $('chatModelSel');
    const prev = sel.value;
    if(!STATE.models.length){
      sel.innerHTML = '<option value="">No local models found</option>';
      return;
    }
    sel.innerHTML = STATE.models.map(m => `<option value="${esc(m.path)}">${esc(m.name)} (${Number(m.size_gib||0).toFixed(1)} GiB · ${m.score||0})</option>`).join('');
    if(prev && STATE.models.some(m => m.path === prev)) sel.value = prev;
  }

  function renderModels(){
    const q = ($('modelSearch').value || '').trim().toLowerCase();
    const list = STATE.models.filter(m => !q || (m.name||'').toLowerCase().includes(q) || (m.category||'').toLowerCase().includes(q) || (m.quant||'').toLowerCase().includes(q));
    if(!list.length){
      $('mbody').innerHTML = '<tr><td colspan="6" class="muted">No matching local models. Click <b>Scan Full PC</b> or browse <b>Model Store</b>.</td></tr>';
      return;
    }
    $('mbody').innerHTML = list.map(m => {
      const running = STATE.serverRunning && STATE.activeModel && (STATE.activeModel === m.path || String(STATE.activeModel).includes(m.name));
      const actBtn = running
        ? '<button class="btn sm danger" type="button" data-action="stop-srv">Stop</button>'
        : `<button class="btn sm primary" type="button" data-action="start-srv" data-path="${esc(m.path)}">Launch</button>`;
      return `<tr>
        <td>${scoreBar(m.score)}</td>
        <td><b>${esc(m.name)}</b><div class="dim mono" style="font-size:11.5px">${esc(m.quant || m.arch || '')}</div></td>
        <td class="mono">${Number(m.size_gib||0).toFixed(1)} GiB</td>
        <td><span class="pill">${esc(m.speed_plain || m.speed_label || '—')}</span> <span class="pill sky">${esc(m.purpose_plain || m.category || 'llm')}</span></td>
        <td class="muted" style="font-size:12.5px">${esc(m.verdict || m.placement || '—')}</td>
        <td>${actBtn}</td>
      </tr>`;
    }).join('');
  }

  async function startServer(modelPath){
    if(!modelPath) return;
    $('modelsStatus').innerHTML = `<span class="warn">Starting ${esc(modelPath.split(/[\\/]/).pop())}…</span>`;
    try{
      const ctx = parseInt($('ctxsel').value || '8192', 10);
      const kv = $('kvsel').value || 'q8';
      const r = await api('/api/server/start', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({model: modelPath, ctx, kv})
      });
      if(r.ok === false) throw new Error(r.why || r.error || 'Start failed');
      $('modelsStatus').innerHTML = '<span class="ok">Model server started.</span>';
      await loadStatus();
      renderModels();
    } catch(e){
      $('modelsStatus').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  }

  async function stopServer(){
    try{
      await api('/api/server/stop', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
      await loadStatus();
      renderModels();
    } catch(e){
      $('modelsStatus').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  }

  $('mbody').addEventListener('click', e => {
    const btn = e.target.closest('button[data-action]');
    if(!btn) return;
    if(btn.dataset.action === 'start-srv') startServer(btn.dataset.path);
    if(btn.dataset.action === 'stop-srv') stopServer();
  });
  $('modelSearch').addEventListener('input', renderModels);
  $('ctxsel').addEventListener('change', loadModels);
  $('kvsel').addEventListener('change', loadModels);

  $('scanBtn').addEventListener('click', async () => {
    const b = $('scanBtn'); const prev = b.textContent;
    b.disabled = true; b.textContent = 'Scanning…';
    try{
      const r = await api('/api/scan', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
      $('modelsStatus').innerHTML = `<span class="ok">Found ${r.count ?? 0} model(s).</span>`;
      await loadModels();
    } catch(e){
      $('modelsStatus').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    } finally {
      b.disabled = false; b.textContent = prev;
    }
  });

  $('cleanRamBtn').addEventListener('click', async () => {
    const b = $('cleanRamBtn'); b.disabled = true;
    try{
      const r = await api('/api/ram/clean', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({dry_run:false})});
      const rep = r.report || r;
      $('modelsStatus').innerHTML = `<span class="ok">RAM cleaned (${rep.gain_mib != null ? rep.gain_mib + ' MiB freed' : 'done'}).</span>`;
      await loadStatus();
    } catch(e){
      $('modelsStatus').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    } finally { b.disabled = false; }
  });

  $('discoverBtn').addEventListener('click', async () => {
    const box = $('importBox');
    box.style.display = 'flex';
    box.innerHTML = '<div class="muted">Scanning Ollama, LM Studio, and Hugging Face caches…</div>';
    try{
      const d = await api('/api/import/discover');
      const ms = d.models || [];
      if(!ms.length){ box.innerHTML = '<div class="muted">No external GGUF models found.</div>'; return; }
      box.innerHTML = ms.slice(0,12).map(m => `
        <div class="row-item">
          <div style="min-width:0;flex:1">
            <b>${esc(m.name || m.model || '?')}</b> <span class="pill">${esc(m.source || 'auto')}</span>
            <div class="dim mono" style="font-size:11.5px;overflow:hidden;text-overflow:ellipsis">${esc(m.path || '')}</div>
          </div>
          <button class="btn sm primary" type="button" data-import-path="${esc(m.path || m.name || '')}" data-import-src="${esc(m.source || 'auto')}">Import</button>
        </div>`).join('');
    } catch(e){
      box.innerHTML = `<div class="fail">${esc(e.message)}</div>`;
    }
  });

  $('importBox').addEventListener('click', async e => {
    const btn = e.target.closest('button[data-import-path]');
    if(!btn) return;
    btn.disabled = true; btn.textContent = 'Importing…';
    try{
      const r = await api('/api/import', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({source_or_path: btn.dataset.importPath, source: btn.dataset.importSrc, mode:'link'})
      });
      if(r.ok === false) throw new Error(r.error || 'Import failed');
      $('importBox').innerHTML = `<div class="ok">Imported → ${esc(r.dest || r.path || btn.dataset.importPath)}</div>`;
      await loadModels();
    } catch(err){
      btn.disabled = false; btn.textContent = 'Import';
      $('modelsStatus').innerHTML = `<span class="fail">${esc(err.message)}</span>`;
    }
  });

  /* ---- CHAT & AGENT ---- */
  $('chatSrvBtn').addEventListener('click', () => {
    if(STATE.serverRunning) stopServer();
    else startServer($('chatModelSel').value);
  });

  $('promptChips').addEventListener('click', e => {
    const c = e.target.closest('.chip[data-prompt]');
    if(c){ $('chatInput').value = c.dataset.prompt; $('chatInput').focus(); }
  });

  function renderChat(){
    const stream = $('chatStream');
    if(!STATE.chat.length){
      stream.innerHTML = '<div class="empty"><div style="font-weight:700;color:var(--text);margin-bottom:4px">RAPTOR Dark Forge Ready</div><div>Select a local GGUF model and click <b>Start Server</b>, or send a prompt once running.</div></div>';
      return;
    }
    stream.innerHTML = STATE.chat.map((m, i) => {
      const actions = m.role === 'assistant' ? `
        <div class="msg-actions">
          <button class="btn sm ghost" type="button" data-chat-act="copy" data-idx="${i}">Copy</button>
          <button class="btn sm ghost" type="button" data-chat-act="teach" data-idx="${i}">Teach / Fix Mistake</button>
        </div>
        ${m.teaching ? `
        <div class="teach-box" data-teach-idx="${i}">
          <input class="inp" type="text" placeholder="What went wrong? (optional)" data-teach-err="${i}">
          <textarea class="inp" placeholder="Provide the ideal / corrected answer…" data-teach-fix="${i}"></textarea>
          <div style="display:flex;gap:8px;justify-content:flex-end">
            <button class="btn sm" type="button" data-chat-act="cancel-teach" data-idx="${i}">Cancel</button>
            <button class="btn sm primary" type="button" data-chat-act="save-teach" data-idx="${i}">Save Lesson</button>
          </div>
        </div>` : ''}` : '';
      const traceHtml = (m.role === 'assistant' && Array.isArray(m.tool_trace) && m.tool_trace.length)
        ? `<div class="chips" style="margin:6px 0 2px">${m.tool_trace.map(t => {
            const name = esc(t.name || t.tool || 'tool');
            const ok = t.ok !== false;
            return `<span class="pill ${ok ? 'sky' : 'fail'}" style="font-size:11px;padding:2px 8px">${name}</span>`;
          }).join('')}</div>`
        : '';
      return `<div class="msg ${esc(m.role)}">
        <div class="msg-hd"><span class="msg-role">${esc(m.role)}</span><span class="dim">${esc(m.meta || '')}</span></div>
        ${traceHtml}
        <div class="msg-body">${renderMd(m.content)}</div>
        ${actions}
      </div>`;
    }).join('');
    stream.scrollTop = stream.scrollHeight;
  }

  $('chatStream').addEventListener('click', async e => {
    const btn = e.target.closest('button[data-chat-act]');
    if(!btn) return;
    const idx = Number(btn.dataset.idx);
    const msg = STATE.chat[idx];
    if(!msg) return;
    const act = btn.dataset.chatAct;
    if(act === 'copy'){
      try{ await navigator.clipboard.writeText(msg.content); btn.textContent = 'Copied!'; setTimeout(()=>btn.textContent='Copy',1200); } catch(_){}
    } else if(act === 'teach'){
      msg.teaching = !msg.teaching; renderChat();
    } else if(act === 'cancel-teach'){
      msg.teaching = false; renderChat();
    } else if(act === 'save-teach'){
      const errInp = document.querySelector(`[data-teach-err="${idx}"]`);
      const fixInp = document.querySelector(`[data-teach-fix="${idx}"]`);
      const prevUser = [...STATE.chat.slice(0, idx)].reverse().find(x => x.role === 'user');
      btn.disabled = true; btn.textContent = 'Saving…';
      try{
        await api('/api/learn/mistake', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({
            prompt: prevUser ? prevUser.content : '',
            initial_output: msg.content,
            error: (errInp && errInp.value) || 'User correction',
            corrected_output: (fixInp && fixInp.value) || ''
          })
        });
        msg.teaching = false;
        msg.meta = (msg.meta ? msg.meta + ' · ' : '') + 'Lesson saved';
        renderChat();
      } catch(err){
        btn.disabled = false; btn.textContent = 'Save Lesson';
        STATE.chat.push({role:'system', content:'Could not save mistake: ' + err.message});
        renderChat();
      }
    }
  });

  async function sendChat(){
    const inp = $('chatInput');
    const text = inp.value.trim();
    if(!text || STATE.streaming) return;
    inp.value = '';
    STATE.chat.push({role:'user', content: text});

    const sendBtn = $('chatSendBtn');
    const stopBtn = $('chatStopBtn');
    const tools = $('chatTools').value;
    const verify = $('chatVerify').value;
    const useStream = (tools === 'off' && verify === 'none');
    const payload = {
      messages: STATE.chat.filter(m => m.role === 'user' || m.role === 'assistant').map(m => ({role:m.role, content:m.content})),
      mode: $('chatMode').value,
      verify,
      tools_profile: tools,
    };

    STATE.chatAbort = new AbortController();
    STATE.streaming = true;
    sendBtn.disabled = true; sendBtn.textContent = useStream ? 'Streaming…' : 'Thinking…';
    stopBtn.style.display = '';

    const t0 = performance.now();
    if(useStream){
      const aMsg = {role:'assistant', content:'', meta:`${payload.mode} · streaming…`};
      STATE.chat.push(aMsg);
      renderChat();
      const streamEl = $('chatStream');
      const lastMsgEl = streamEl.lastElementChild;
      const bodyEl = lastMsgEl ? lastMsgEl.querySelector('.msg-body') : null;
      const metaEl = lastMsgEl ? lastMsgEl.querySelector('.msg-hd .dim') : null;
      let tokCount = 0;
      let finalTps = null;

      try{
        const resp = await fetch('/api/chat/stream', {
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body: JSON.stringify(payload),
          signal: STATE.chatAbort.signal,
        });
        if(!resp.ok){
          let errJson = {};
          try{ errJson = await resp.json(); } catch(_){}
          throw new Error(errJson.error || errJson.why || ('HTTP ' + resp.status));
        }
        if(!resp.body || !resp.body.getReader){
          throw new Error('Streaming not supported by browser');
        }
        const reader = resp.body.getReader();
        const dec = new TextDecoder('utf-8');
        let buf = '';
        let doneFlag = false;

        while(!doneFlag){
          const {value, done} = await reader.read();
          if(done) break;
          buf += dec.decode(value, {stream: true});
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for(const rawLine of lines){
            const line = rawLine.trim();
            if(!line || !line.startsWith('data:')) continue;
            const dataStr = line.slice(5).trim();
            if(!dataStr || dataStr === '[DONE]'){ doneFlag = true; break; }
            let ev = null;
            try{ ev = JSON.parse(dataStr); } catch(_){ continue; }
            if(ev.error) throw new Error(ev.error);
            if(ev.delta){
              aMsg.content += ev.delta;
              tokCount += 1;
              const elapsed = (performance.now() - t0) / 1000;
              const liveTps = elapsed > 0.05 ? (tokCount / elapsed).toFixed(1) : '0.0';
              $('chatPerfPill').textContent = `${liveTps} tok/s · VRAM ${STATE.vramTxt}`;
              if(bodyEl) bodyEl.innerHTML = renderMd(aMsg.content);
              streamEl.scrollTop = streamEl.scrollHeight;
            }
            if(ev.done){
              if(ev.content && !aMsg.content) aMsg.content = ev.content;
              const tm = ev.timings || {};
              const usg = ev.usage || {};
              const elapsed = (performance.now() - t0) / 1000;
              if(tm.predicted_per_second != null) finalTps = Number(tm.predicted_per_second);
              else if(tm.tok_s != null) finalTps = Number(tm.tok_s);
              else if(usg.completion_tokens != null && elapsed > 0.05) finalTps = Number(usg.completion_tokens) / elapsed;
              doneFlag = true;
              break;
            }
          }
        }
        const dt = ((performance.now() - t0)/1000).toFixed(1);
        const tpsStr = finalTps != null ? finalTps.toFixed(1) : (Number(dt) > 0.05 ? (tokCount / Number(dt)).toFixed(1) : '0.0');
        aMsg.meta = `${payload.mode} · ${dt}s · ${tpsStr} tok/s`;
        $('chatPerfPill').textContent = `${tpsStr} tok/s · VRAM ${STATE.vramTxt}`;
      } catch(e){
        const dt = ((performance.now() - t0)/1000).toFixed(1);
        if(e && e.name === 'AbortError'){
          aMsg.meta = `${payload.mode} · stopped (${dt}s)`;
          if(metaEl) metaEl.textContent = aMsg.meta;
        } else {
          if(!aMsg.content) STATE.chat.pop();
          STATE.chat.push({role:'system', content: 'Chat error: ' + (e.message || e)});
        }
      } finally {
        STATE.streaming = false;
        STATE.chatAbort = null;
        stopBtn.style.display = 'none';
        sendBtn.disabled = false; sendBtn.textContent = 'Send';
        renderChat();
        loadStatus();
        loadLearn();
      }
      return;
    }

    renderChat();
    try{
      const r = await fetch('/api/chat', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify(payload), signal: STATE.chatAbort.signal
      });
      let res = {};
      try{ res = await r.json(); } catch(_){}
      if(!r.ok) throw new Error(res.error || res.why || ('HTTP ' + r.status));
      const reply = (res.choices && res.choices[0] && res.choices[0].message && res.choices[0].message.content)
        || res.reply || res.output || res.content || res.text || JSON.stringify(res);
      const dt = ((performance.now() - t0)/1000).toFixed(1);
      const toolTrace = Array.isArray(res.tool_trace) ? res.tool_trace : [];
      STATE.chat.push({role:'assistant', content: String(reply), meta: `${payload.mode} · ${dt}s`, tool_trace: toolTrace});
    } catch(e){
      if(e && e.name === 'AbortError'){
        STATE.chat.push({role:'system', content: 'Generation stopped by user.'});
      } else {
        STATE.chat.push({role:'system', content: 'Chat error: ' + e.message});
      }
    } finally {
      STATE.streaming = false;
      STATE.chatAbort = null;
      stopBtn.style.display = 'none';
      sendBtn.disabled = false; sendBtn.textContent = 'Send';
      renderChat();
      loadStatus();
      loadLearn();
    }
  }

  $('chatStopBtn').addEventListener('click', () => {
    if(STATE.chatAbort) STATE.chatAbort.abort();
  });
  $('chatSendBtn').addEventListener('click', sendChat);
  $('chatClearBtn').addEventListener('click', () => { STATE.chat = []; renderChat(); });
  $('chatInput').addEventListener('keydown', e => {
    if(e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); sendChat(); }
  });

  /* ---- MODEL STORE ---- */
  $('hfCatPills').addEventListener('click', e => {
    const b = e.target.closest('.chip[data-cat]');
    if(!b) return;
    STATE.hfCat = b.dataset.cat;
    document.querySelectorAll('#hfCatPills .chip').forEach(x => x.classList.toggle('active', x === b));
    searchHF();
  });
  $('hfCensToggle').addEventListener('click', e => {
    const b = e.target.closest('.chip[data-cens]');
    if(!b) return;
    STATE.hfCens = b.dataset.cens;
    document.querySelectorAll('#hfCensToggle .chip').forEach(x => x.classList.toggle('active', x === b));
    searchHF();
  });
  $('hfSearchBtn').addEventListener('click', searchHF);
  $('hfq').addEventListener('keydown', e => { if(e.key === 'Enter') searchHF(); });

  async function searchHF(){
    const q = $('hfq').value.trim();
    const compat = $('hfcompat').checked ? 1 : 0;
    const ctx = $('ctxsel').value || '8192';
    const kv = $('kvsel').value || 'q8';
    $('hfmsg').textContent = 'Searching Hugging Face…';
    try{
      const url = `/api/hf/search?q=${encodeURIComponent(q)}&category=${encodeURIComponent(STATE.hfCat)}&censored=${encodeURIComponent(STATE.hfCens)}&compatible=${compat}&sort=score&ctx=${ctx}&kv=${kv}`;
      const d = await api(url);
      const dv = d.device || {};
      $('hfdev').textContent = dv.gpu ? `(${dv.gpu} · ${dv.vram_gb} GB VRAM)` : '';
      const rows = (d.results || []).sort((a,b) => (b.score||0) - (a.score||0));
      $('hfmsg').textContent = `${rows.length} model(s) found`;
      if(!rows.length){
        $('hfbody').innerHTML = '<tr><td colspan="6" class="muted">No matching models. Try disabling "Compatible with my PC only".</td></tr>';
        return;
      }
      $('hfbody').innerHTML = rows.map(r => {
        const unc = r.censored_mode === 'uncensored';
        return `<tr>
          <td>${scoreBar(r.score)}</td>
          <td><span class="pill ${unc ? 'warn' : 'sky'}">${unc ? 'Uncensored' : 'Standard'}</span></td>
          <td><b>${esc(r.id)}</b><div class="dim" style="font-size:12px">${esc(r.purpose_plain || r.category || 'llm')} · ${(r.downloads||0).toLocaleString()} dl</div></td>
          <td class="mono">~${Number(r.est_size_gb||0).toFixed(1)} GB</td>
          <td class="muted" style="font-size:12.5px">${esc(r.plain_reason || r.verdict || '')}</td>
          <td><button class="btn sm primary" type="button" data-dl-repo="${esc(r.id)}">Download</button></td>
        </tr>`;
      }).join('');
    } catch(e){
      $('hfmsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  }

  $('hfbody').addEventListener('click', async e => {
    const btn = e.target.closest('button[data-dl-repo]');
    if(!btn) return;
    const repo = btn.dataset.dlRepo;
    btn.disabled = true; btn.textContent = 'Starting…';
    $('hfmsg').innerHTML = `<span class="warn">Downloading ${esc(repo)}…</span>`;
    try{
      let res;
      try{
        res = await api('/api/hf/download', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({repo, target: repo})});
      } catch(err){
        if(err.status === 404) res = await api('/api/pull', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({target: repo})});
        else throw err;
      }
      if(res.ok === false) throw new Error(res.error || 'Download failed');
      $('hfmsg').innerHTML = `<span class="ok">Download queued/complete: ${esc(repo)}</span>`;
      pollDownloads();
      loadModels();
    } catch(err){
      $('hfmsg').innerHTML = `<span class="fail">${esc(err.message)}</span>`;
    } finally {
      btn.disabled = false; btn.textContent = 'Download';
    }
  });

  async function pollDownloads(){
    if(document.hidden) return;
    try{
      const d = await api('/api/downloads');
      const items = d.downloads || d.active || [];
      if(!items.length){ $('dlStrip').style.display = 'none'; return; }
      $('dlStrip').style.display = 'block';
      $('dlList').innerHTML = items.map(x => `
        <div class="row-item">
          <span><b>${esc(x.repo || x.target || '?')}</b> <span class="muted">${esc(x.status || '')}</span></span>
          <span class="mono">${x.progress != null ? Math.round(x.progress) + '%' : ''}</span>
        </div>`).join('');
      if(STATE.view === 'store' && !document.hidden) setTimeout(pollDownloads, 2000);
    } catch(_){
      $('dlStrip').style.display = 'none';
    }
  }

  /* ---- SELF-LEARNING ---- */
  async function loadLearn(){
    try{
      let l;
      try{ l = await api('/api/learn/status'); } catch(e){ if(e.status === 404) l = await api('/api/learn'); else throw e; }
      let t = {};
      try{ t = await api('/api/train/status'); } catch(e){ if(e.status === 404) try{ t = await api('/api/train'); } catch(_){} }
      $('lrnVer').textContent = 'v' + (l.version ?? 0);
      $('lrnRate').textContent = l.smart_rate != null ? Number(l.smart_rate).toFixed(1) + '%' : '—';
      const skills = l.skills || [];
      $('lrnSkillsCount').textContent = String(l.skill_count ?? skills.length);
      $('trnAdapters').textContent = String(t.adapters ?? 0);
      $('playbookList').innerHTML = skills.length ? skills.slice(0,25).map(s => `
        <div class="row-item">
          <div style="min-width:0;flex:1">
            <b>${esc(s.name || s.id || 'Rule')}</b>
            <div class="muted" style="font-size:12.5px">${esc(s.instruction || s.rule || '')}</div>
          </div>
          <span class="pill num">${Math.round((Number(s.confidence||0))*100)}% · ${s.hits||1}x</span>
        </div>`).join('') : '<div class="empty">No playbook rules learned yet.</div>';
      const mistakes = l.mistakes || [];
      $('mistakesList').innerHTML = mistakes.length ? mistakes.slice(0,20).map(m => `
        <div class="row-item">
          <div style="min-width:0;flex:1">
            <b>${esc((m.prompt || '').slice(0,80) || 'Mistake')}</b>
            <div class="fail" style="font-size:12px">${esc(m.error || '')}</div>
            ${m.corrected_output ? `<div class="ok" style="font-size:12px">Fix: ${esc(String(m.corrected_output).slice(0,120))}</div>` : ''}
          </div>
        </div>`).join('') : '<div class="empty">No mistakes logged yet. Use "Teach / Fix Mistake" in Chat.</div>';
    } catch(e){
      $('learnMsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  }

  $('reflectBtn').addEventListener('click', async () => {
    const b = $('reflectBtn'); b.disabled = true; $('learnMsg').textContent = 'Reflecting on mistakes…';
    try{
      const r = await api('/api/learn/reflect', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
      $('learnMsg').innerHTML = `<span class="ok">Reflection complete (${esc(r.added ?? r.lessons ?? 0)} lesson(s) updated).</span>`;
      loadLearn();
    } catch(e){ $('learnMsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`; }
    finally { b.disabled = false; }
  });

  async function runWebResearch(){
    const inp = $('researchTopic');
    const topic = (inp.value || '').trim();
    if(!topic){ $('learnMsg').innerHTML = '<span class="fail">Enter a topic to research.</span>'; inp.focus(); return; }
    const b = $('researchBtn'); b.disabled = true; b.textContent = 'Researching…';
    $('learnMsg').textContent = `Searching 2026 web for "${topic}"…`;
    try{
      const r = await api('/api/learn/research', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({topic})});
      const added = r.lessons_added ?? (Array.isArray(r.lessons) ? r.lessons.length : 0);
      const srcs = Array.isArray(r.sources) ? r.sources.length : 0;
      $('learnMsg').innerHTML = `<span class="${r.ok===false?'fail':'ok'}">Learned ${added} rule(s) from ${srcs} web source(s) for "${esc(topic)}".</span>`;
      inp.value = '';
      loadLearn();
    } catch(e){ $('learnMsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`; }
    finally { b.disabled = false; b.textContent = 'Learn from Internet (2026 Web Research)'; }
  }
  $('researchBtn').addEventListener('click', runWebResearch);
  $('researchTopic').addEventListener('keydown', e => { if(e.key === 'Enter'){ e.preventDefault(); runWebResearch(); } });

  async function runAutoTrain(dry){
    $('learnMsg').textContent = dry ? 'Running fine-tune dry run…' : 'Starting auto fine-tune…';
    try{
      const r = await api('/api/train/auto', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({dry_run: dry})});
      $('learnMsg').innerHTML = `<span class="${r.ok===false?'fail':'ok'}">${esc(r.message || r.status || (dry ? 'Dry-run complete' : 'Training started'))}</span>`;
      loadLearn();
    } catch(e){ $('learnMsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`; }
  }
  $('autoTrainDryBtn').addEventListener('click', () => runAutoTrain(true));
  $('autoTrainBtn').addEventListener('click', () => runAutoTrain(false));

  /* ---- CONNECT & TOOLS ---- */
  $('connTargets').addEventListener('click', e => {
    const b = e.target.closest('.chip[data-conn]');
    if(b) loadConnect(b.dataset.conn, b);
  });

  async function loadConnect(target, el){
    STATE.connTarget = target;
    document.querySelectorAll('#connTargets .chip').forEach(c => c.classList.toggle('active', c === el || c.dataset.conn === target));
    $('connMsg').textContent = '';
    try{
      const d = await api('/api/connect?target=' + encodeURIComponent(target));
      $('connPath').textContent = `${d.config_path || target} (${d.format || 'config'})`;
      $('connPreview').textContent = d.content || JSON.stringify(d.env || d, null, 2);
    } catch(e){
      $('connPreview').textContent = 'Connect error: ' + e.message;
    }
  }

  $('copyConnBtn').addEventListener('click', async () => {
    try{
      await navigator.clipboard.writeText($('connPreview').textContent);
      $('connMsg').innerHTML = '<span class="ok">Copied to clipboard</span>';
    } catch(_){}
  });

  $('applyConnBtn').addEventListener('click', async () => {
    $('connMsg').textContent = 'Applying…';
    try{
      const r = await api('/api/connect/apply', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({target: STATE.connTarget})});
      if(r.ok === false) throw new Error(r.error || 'Apply failed');
      $('connMsg').innerHTML = `<span class="ok">Applied → ${esc(r.config_path || '')}</span>`;
    } catch(e){
      $('connMsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  });

  async function loadTools(){
    try{
      const d = await api('/api/tools?profile=all');
      STATE.tools = d.tools || [];
      $('toolSel').innerHTML = STATE.tools.map(t => `<option value="${esc(t.name)}">${esc(t.name)} (${esc(t.risk || 'safe')})</option>`).join('') || '<option value="">No tools</option>';
      updateToolDesc();
    } catch(e){
      $('toolDesc').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  }
  function updateToolDesc(){
    const t = STATE.tools.find(x => x.name === $('toolSel').value);
    $('toolDesc').textContent = t ? t.description : '—';
  }
  $('toolSel').addEventListener('change', updateToolDesc);
  $('runToolBtn').addEventListener('click', async () => {
    const name = $('toolSel').value;
    if(!name) return;
    $('toolOut').textContent = 'Running ' + name + '…';
    try{
      const args = JSON.parse($('toolArgs').value || '{}');
      const res = await api('/api/tools/test', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({name, args, allow_exec: $('toolExec').checked})
      });
      $('toolOut').textContent = JSON.stringify(res, null, 2);
    } catch(e){
      $('toolOut').textContent = 'Error: ' + e.message;
    }
  });

  /* ---- ENGINE & SYSTEM ---- */
  $('installEngBtn').addEventListener('click', async () => {
    const b = $('installEngBtn'); b.disabled = true;
    const backend = $('engBackend').value;
    $('engMsg').innerHTML = `<span class="warn">Installing ${esc(backend)} engine…</span>`;
    try{
      const r = await api('/api/engines/install', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({backend})});
      if(r.ok === false) throw new Error(r.error || 'Install failed');
      $('engMsg').innerHTML = `<span class="ok">Engine ready: ${esc(r.dir || r.path || backend)}</span>`;
    } catch(e){
      $('engMsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    } finally { b.disabled = false; }
  });

  $('applyTurboBtn').addEventListener('click', async () => {
    const profile = $('turbosel').value;
    $('turboMsg').textContent = 'Applying…';
    try{
      const r = await api('/api/turbo', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({profile})});
      if(r.ok === false) throw new Error(r.error || 'Turbo failed');
      $('turboMsg').innerHTML = `<span class="ok">Turbo profile "${esc(profile)}" applied.</span>`;
    } catch(e){
      $('turboMsg').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  });

  async function runDoctor(quick){
    $('docsum').textContent = 'Running PC Health Doctor…';
    try{
      const d = await api('/api/doctor?quick=' + (quick ? 1 : 0));
      const c = d.counts || {};
      $('docsum').innerHTML = `<span class="fail">${c.fail||0} failed</span> · <span class="warn">${c.warn||0} warn</span> · <span class="ok">${c.ok||0} ok</span> · ${c.info||0} info`;
      const items = d.findings || d.checks || [];
      $('doc').innerHTML = items.length ? items.map(f => {
        const lvl = (f.level || f.status || 'info').toLowerCase();
        const cls = lvl === 'fail' || lvl === 'error' ? 'fail' : lvl === 'warn' ? 'warn' : lvl === 'ok' ? 'ok' : 'sky';
        return `<div class="row-item"><div><b class="${cls}">${esc(lvl.toUpperCase())}</b> · <b>${esc(f.name || f.title || '')}</b><div class="muted" style="font-size:12.5px">${esc(f.message || f.detail || '')}</div></div></div>`;
      }).join('') : '<div class="empty">No findings reported.</div>';
    } catch(e){
      $('docsum').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  }
  $('docQuickBtn').addEventListener('click', () => runDoctor(true));
  $('docFullBtn').addEventListener('click', () => runDoctor(false));

  async function checkUpdate(force){
    try{
      const u = await api('/api/update/check' + (force ? '?force=1' : ''));
      const b = $('updateBadge');
      if(u && u.update_available){
        b.textContent = 'Update v' + u.latest_version;
        b.style.display = '';
        $('updBox').innerHTML = `<span class="ok">Update available: v${esc(u.latest_version)}</span>`;
      } else {
        b.style.display = 'none';
        $('updBox').textContent = `Up to date (v${(u && u.current_version) || '—'}).`;
      }
    } catch(e){
      $('updBox').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
    }
  }

  async function applyUpdate(){
    const b = $('updateBadge');
    if(b){ b.disabled = true; b.textContent = 'Updating…'; }
    $('updBox').textContent = 'Applying update…';
    try{
      const r = await api('/api/update/apply', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
      if(r.ok === false) throw new Error(r.error || 'Update failed');
      $('updBox').innerHTML = '<span class="ok">Updated! Restart RAPTOR to use the new version.</span>';
      if(b) b.textContent = 'Restart RAPTOR';
    } catch(e){
      $('updBox').innerHTML = `<span class="fail">${esc(e.message)}</span>`;
      if(b){ b.disabled = false; checkUpdate(false); }
    }
  }
  $('chkUpdBtn').addEventListener('click', () => checkUpdate(true));
  $('appUpdBtn').addEventListener('click', applyUpdate);
  $('updateBadge').addEventListener('click', applyUpdate);

  $('quitBtn').addEventListener('click', async () => {
    try{ await api('/api/app/quit', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'}); } catch(_){}
    document.body.innerHTML = '<div style="padding:48px;text-align:center;color:var(--text-2)">RAPTOR Desktop App closed. You may close this window.</div>';
  });

  /* ---- BENCHMARK ---- */
  function extractBenchMetrics(r){
    const rec = r.record || r;
    let pp = rec.pp_tps ?? rec.pp ?? r.pp_tps ?? r.pp ?? null;
    let tg = rec.tg_tps ?? rec.tg ?? r.tg_tps ?? r.tg ?? null;
    const rows = r.summary || rec.tests || r.tests || [];
    if(Array.isArray(rows)){
      for(const row of rows){
        const t = String(row.test || row.name || '').toLowerCase();
        const val = row.tps ?? row.avg_ts ?? row.ts ?? row['t/s'];
        if(val != null){
          if(pp == null && t.startsWith('pp')) pp = Number(val);
          if(tg == null && t.startsWith('tg')) tg = Number(val);
        }
      }
    }
    return {pp, tg};
  }

  async function runBench(btn, outEl){
    const model = STATE.activeModel || $('chatModelSel').value || (STATE.models[0] && STATE.models[0].path) || '';
    const prev = btn ? btn.textContent : '';
    if(btn){ btn.disabled = true; btn.textContent = 'Benchmarking…'; }
    if(outEl) outEl.innerHTML = '<span class="warn">Running llama-bench…</span>';
    try{
      const r = await api('/api/bench', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({model})
      });
      if(r.ok === false) throw new Error(r.error || r.why || 'Benchmark failed');
      const {pp, tg} = extractBenchMetrics(r);
      const ppTxt = pp != null ? Number(pp).toFixed(1) + ' tok/s' : '—';
      const tgTxt = tg != null ? Number(tg).toFixed(1) + ' tok/s' : '—';
      const msg = `<span class="ok">Bench: pp ${esc(ppTxt)} · tg ${esc(tgTxt)}</span>`;
      if($('modelsStatus')) $('modelsStatus').innerHTML = msg;
      if($('benchMsg')) $('benchMsg').innerHTML = msg;
    } catch(e){
      const errHtml = `<span class="fail">${esc(e.message)}</span>`;
      if(outEl) outEl.innerHTML = errHtml;
    } finally {
      if(btn){ btn.disabled = false; btn.textContent = prev; }
    }
  }
  $('benchModelsBtn').addEventListener('click', () => runBench($('benchModelsBtn'), $('modelsStatus')));
  $('benchSysBtn').addEventListener('click', () => runBench($('benchSysBtn'), $('benchMsg')));

  /* ---- COMMAND PALETTE (Ctrl+K / Cmd+K) ---- */
  function buildCmdkItems(query){
    const q = (query || '').trim().toLowerCase();
    const items = [
      {title:'View: Chat & Agent', sub:'Ctrl+1', run:() => switchView('chat')},
      {title:'View: My Models & PC', sub:'Ctrl+2', run:() => switchView('models')},
      {title:'View: Model Store', sub:'Ctrl+3', run:() => switchView('store')},
      {title:'View: Self-Learning', sub:'Ctrl+4', run:() => switchView('learn')},
      {title:'View: Connect & Tools', sub:'Ctrl+5', run:() => switchView('connect')},
      {title:'View: Engine & System', sub:'Ctrl+6', run:() => switchView('system')},
      {title:'Clean RAM', sub:'Free cached system memory', run:() => { switchView('models'); $('cleanRamBtn').click(); }},
      {title:'Scan Full PC', sub:'Discover local GGUF models', run:() => { switchView('models'); $('scanBtn').click(); }},
      {title:'Reflect on Mistakes', sub:'Distill playbook rules', run:() => { switchView('learn'); $('reflectBtn').click(); }},
      {title:'Apply Turbo', sub:'Apply tuned GPU/KV defaults', run:() => { switchView('system'); $('applyTurboBtn').click(); }},
      {title:'Benchmark Model', sub:'Measure pp / tg tok/s', run:() => runBench($('benchModelsBtn'), $('modelsStatus'))},
      {title: STATE.serverRunning ? 'Stop Server' : 'Start Server', sub:'Toggle active model server', run:() => $('chatSrvBtn').click()},
    ];
    for(const m of STATE.models){
      items.push({
        title: 'Switch Model: ' + m.name,
        sub: `${Number(m.size_gib||0).toFixed(1)} GiB · score ${m.score||0}`,
        run: () => {
          $('chatModelSel').value = m.path;
          switchView('chat');
          startServer(m.path);
        }
      });
    }
    if(!q) return items;
    return items.filter(it => it.title.toLowerCase().includes(q) || it.sub.toLowerCase().includes(q));
  }

  function renderCmdk(){
    const items = buildCmdkItems($('cmdkInput').value);
    STATE.cmdkIdx = Math.max(0, Math.min(STATE.cmdkIdx, Math.max(0, items.length - 1)));
    const list = $('cmdkList');
    if(!items.length){
      list.innerHTML = '<div class="muted" style="padding:14px;text-align:center">No matching commands.</div>';
      return;
    }
    list.innerHTML = items.map((it, idx) => `
      <button class="cmdk-item${idx === STATE.cmdkIdx ? ' active' : ''}" type="button" data-cmdk-idx="${idx}">
        <span>${esc(it.title)}</span>
        <span class="cmdk-item-sub">${esc(it.sub)}</span>
      </button>`).join('');
    list._items = items;
  }

  function openCmdk(){
    $('cmdkOverlay').style.display = 'flex';
    $('cmdkInput').value = '';
    STATE.cmdkIdx = 0;
    renderCmdk();
    $('cmdkInput').focus();
  }
  function closeCmdk(){
    $('cmdkOverlay').style.display = 'none';
  }
  function toggleCmdk(){
    if($('cmdkOverlay').style.display === 'none') openCmdk();
    else closeCmdk();
  }

  $('cmdkBtn').addEventListener('click', toggleCmdk);
  $('cmdkOverlay').addEventListener('click', e => {
    if(e.target === $('cmdkOverlay')) closeCmdk();
  });
  $('cmdkInput').addEventListener('input', () => { STATE.cmdkIdx = 0; renderCmdk(); });
  $('cmdkList').addEventListener('click', e => {
    const b = e.target.closest('.cmdk-item[data-cmdk-idx]');
    if(!b) return;
    const items = $('cmdkList')._items || [];
    const it = items[Number(b.dataset.cmdkIdx)];
    closeCmdk();
    if(it) it.run();
  });
  $('cmdkInput').addEventListener('keydown', e => {
    const items = $('cmdkList')._items || [];
    if(e.key === 'ArrowDown'){ e.preventDefault(); if(items.length){ STATE.cmdkIdx = (STATE.cmdkIdx + 1) % items.length; renderCmdk(); } }
    else if(e.key === 'ArrowUp'){ e.preventDefault(); if(items.length){ STATE.cmdkIdx = (STATE.cmdkIdx - 1 + items.length) % items.length; renderCmdk(); } }
    else if(e.key === 'Enter'){ e.preventDefault(); const it = items[STATE.cmdkIdx]; closeCmdk(); if(it) it.run(); }
    else if(e.key === 'Escape'){ e.preventDefault(); closeCmdk(); }
  });

  document.addEventListener('keydown', e => {
    if((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k'){
      e.preventDefault();
      toggleCmdk();
      return;
    }
    if((e.ctrlKey || e.metaKey) && e.key >= '1' && e.key <= '6'){
      e.preventDefault();
      const v = VIEW_ORDER[Number(e.key) - 1];
      if(v) switchView(v);
      return;
    }
    if(e.key === 'Escape' && $('cmdkOverlay').style.display !== 'none'){
      e.preventDefault();
      closeCmdk();
    }
  });

  /* ---- ZERO-IDLE-CPU VISIBILITY POLLING & INIT ---- */
  function startStatusPolling(){
    if(STATE.statusTimer) clearInterval(STATE.statusTimer);
    if(!document.hidden){
      STATE.statusTimer = setInterval(() => {
        if(!document.hidden) loadStatus();
      }, 5000);
    }
  }
  function stopStatusPolling(){
    if(STATE.statusTimer){ clearInterval(STATE.statusTimer); STATE.statusTimer = null; }
  }
  document.addEventListener('visibilitychange', () => {
    if(document.hidden){
      stopStatusPolling();
    } else {
      loadStatus();
      startStatusPolling();
    }
  });

  loadStatus();
  loadModels();
  checkUpdate(false);
  startStatusPolling();
})();
</script>
</body>
</html>
"""
