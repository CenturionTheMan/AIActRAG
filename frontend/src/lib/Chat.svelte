<script lang="ts">
  import { tick } from 'svelte'
  import { fly, slide } from 'svelte/transition'
  import { markdown } from './markdown.ts'
  import type { Doc, Message, Quota, Step } from './types.ts'

  let { quota, onAsked }: { quota: Quota | null; onAsked: () => void } = $props()

  const EXAMPLES = [
    'What counts as a high-risk AI system?',
    'Do I have to label AI-generated images?',
    'When do the rules for general-purpose AI models apply?',
  ]
  // the consolidated version the db is built from (data/xml/ai_act.info.md): update after `make download`
  const EURLEX = 'https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:02024R1689-20260727'

  // sessionStorage: history survives FAQ navigation and reloads, cleared when the tab closes
  let messages = $state<Message[]>(JSON.parse(sessionStorage.getItem('chat') ?? '[]'))
  $effect(() => sessionStorage.setItem('chat', JSON.stringify(messages)))
  let input = $state('')
  let loading = $state(false)
  let steps = $state<Step[]>([])
  let error = $state('')
  let limitHit = $state(false)

  let blocked = $derived(limitHit || (quota && (quota.user_used >= quota.user_max || quota.global_used >= quota.global_max)))
  let left = $derived(quota ? Math.max(0, quota.user_max - quota.user_used) : null)

  // "EU AI Act > Chapter II - ... > Article 5 - Prohibited AI practices" -> ref "Article 5", title "Prohibited AI practices"
  function label(path: string) {
    const last = path.split(' > ').pop()!
    const i = last.indexOf(' - ')
    return i < 0 ? { ref: last, title: '' } : { ref: last.slice(0, i), title: last.slice(i + 3) }
  }

  async function ask(text = input) {
    const prompt = text.trim()
    if (!prompt || loading || blocked) return
    // failed answers (and their questions) are notices, not conversation, so Gemini never sees them
    const failed = (m?: Message) => m?.role === 'model' && !!m.failed
    const kept = messages.filter((m, i) => !failed(m) && !failed(messages[i + 1]))
    // limits must match AskRequest in backend/api/main.py (20 messages, 4000 chars each), else 422
    const history = kept.slice(-20).map(({ role, message }) => ({ role, message: message.slice(0, 4000) }))
    messages.push({ role: 'user', message: prompt })
    input = ''
    error = ''
    steps = []
    loading = true
    await tick()
    scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' })
    try {
      const r = await fetch('/ask_llm', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, history }),
      })
      if (r.status === 429) limitHit = true
      if (!r.ok || !r.body) {  // quota/validation errors come as plain JSON before any streaming
        const data = await r.json().catch(() => ({}))
        throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${r.status})`)
      }
      const data = await readEvents(r.body)
      if (data.answer !== undefined) {
        messages.push({ role: 'model', message: data.answer, docs: data.docs, open: false })
      } else if (data.docs?.length) {
        messages.push({ role: 'model', failed: true, docs: data.docs, open: true,
          message: `**Google's AI service could not be reached**, so there is no written answer this time. ${data.error} These are the passages of the AI Act that best match your question; this question was not counted towards your daily limit.` })
      } else {
        throw new Error(data.error ?? 'The connection was lost before the answer arrived, please try again')
      }
    } catch (e) {
      messages.pop()  // drop the unanswered question so history stays user/model pairs
      input = prompt
      error = e instanceof Error ? e.message : String(e)
    } finally {
      loading = false
      onAsked()
    }
  }

  // Reads /ask_llm's server-sent events: progress steps go to `steps`, the last event (answer or error) is returned
  async function readEvents(body: ReadableStream<Uint8Array>): Promise<{ answer?: string; error?: string; docs: Doc[] }> {
    const reader = body.getReader()
    const decoder = new TextDecoder()
    let buf = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) return { docs: [] }
      buf += decoder.decode(value, { stream: true })
      let end
      while ((end = buf.indexOf('\n\n')) >= 0) {
        const event = JSON.parse(buf.slice(0, end).replace(/^data: /, ''))
        buf = buf.slice(end + 2)
        if ('status' in event) steps.push(event)
        else return event
      }
    }
  }

  function onKey(e: KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask() }
  }
</script>

<main class="wrap">
  <section aria-label="Conversation" class="conv">
    {#if messages.length === 0}
      <div class="intro">
        <h1 class="serif">Ask anything about the EU AI Act.</h1>
        <p>Answers are written from the official text of Regulation (EU) 2024/1689, with the passages they rely on.</p>
      </div>
      <div class="card">
        <h2>Try asking</h2>
        {#each EXAMPLES as ex}
          <button type="button" class="example" disabled={loading || blocked} onclick={() => ask(ex)}>{ex}</button>
        {/each}
      </div>
    {/if}

    {#each messages as m}
      {#if m.role === 'user'}
        <div class="q-row" in:fly={{ y: 12, duration: 250 }}><div class="q">{m.message}</div></div>
      {:else}
        <article class="a" in:fly={{ y: 12, duration: 300 }}>
          <span class="avatar mono" aria-hidden="true">§</span>
          <div class="a-body">
            <div class="answer serif" class:failed={m.failed}>{@html markdown(m.message)}</div>
            <div class="actions">
              <button type="button" class="btn" aria-expanded={m.open} onclick={() => (m.open = !m.open)}>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 4h12l4 4v12H4z"></path><path d="M8 12h8M8 16h6"></path></svg>
                {m.open ? 'Hide' : 'Show'} sources ({m.docs.length})
              </button>
              <button type="button" class="icon-btn" aria-label="Copy answer" onclick={() => navigator.clipboard.writeText(m.message)}>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"></rect><path d="M16 8V4H4v12h4"></path></svg>
              </button>
              {#if !m.failed}<span class="hint">Generated answer - may be incomplete or wrong.</span>{/if}
            </div>
            {#if m.open}
              <div class="sources" transition:slide={{ duration: 300 }}>
                <div class="sources-head"><b>Retrieved passages</b><span>Top {m.docs.length} of the AI Act, ranked by similarity</span></div>
                {#each m.docs as d}
                  {@const l = label(d.path)}
                  <div class="src">
                    <div class="src-head">
                      <span class="mono ref">{l.ref}</span>
                      <span class="title">{l.title}</span>
                      <span class="mono score">score {d.score.toFixed(3)}</span>
                    </div>
                    <p class="serif">{d.text}</p>
                    <a href="{EURLEX}#{d.section_id}" target="_blank" rel="noreferrer">Open in EUR-Lex</a>
                  </div>
                {/each}
              </div>
            {/if}
          </div>
        </article>
      {/if}
    {/each}

    {#if loading}
      <article class="a" aria-live="polite">
        <span class="avatar mono" aria-hidden="true">§</span>
        <ol class="steps">
          {#each steps as s, i}
            {@const current = i === steps.length - 1 && !s.warn}
            <li class:warn={s.warn} class:current><span class="mark" aria-hidden="true">{s.warn ? '✕' : current ? '…' : '✓'}</span>{s.status}</li>
          {:else}
            <li class="current"><span class="mark" aria-hidden="true">…</span>Starting</li>
          {/each}
        </ol>
      </article>
    {/if}
  </section>

  <aside>
    {#if quota}
      <div class="card plain">
        <h2>Limits</h2>
        <p>Each visitor can send {quota.user_max} questions per day. All visitors share a pool of {quota.global_max} questions per day. Both reset at midnight Pacific time.</p>
        <p>No account, no login. Questions are not logged.</p>
        <p>I don't collect your data, but questions are sent to Google Gemini, and Google may use them to train its models. Don't enter personal or confidential information.</p>
      </div>
    {/if}
  </aside>
</main>

<div class="dock">
  <div class="wrap">
    <div class="composer">
      {#if blocked}
        <div role="status" class="notice"><b>Daily limit reached.</b> Questions open again at midnight Pacific time. You can still read the AI Act on <a href={EURLEX}>EUR-Lex</a>.</div>
      {:else if error}
        <div role="alert" class="notice">{error}</div>
      {/if}
      <form onsubmit={(e) => { e.preventDefault(); ask() }}>
        <label for="q" class="sr-only">Ask about the AI Act</label>
        <textarea id="q" rows="2" maxlength="2000" bind:value={input} onkeydown={onKey} disabled={blocked}
          placeholder={blocked ? 'Daily limit reached' : 'Ask about the AI Act...'}></textarea>
        <button type="submit" class="send" disabled={blocked || loading || !input.trim()}>Ask
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"></path></svg>
        </button>
      </form>
      <div class="foot">
        <span>{quota ? `${left} of ${quota.user_max} questions left today` : ''}</span>
        <span>Not legal advice - may make mistakes</span>
      </div>
    </div>
  </div>
</div>

<style>
  main { flex: 1 1 auto; width: 100%; padding-top: 32px; display: flex; flex-wrap: wrap; gap: 32px; align-items: flex-start; }
  .conv { flex: 999 1 560px; min-width: 0; display: flex; flex-direction: column; gap: 28px; }
  .intro h1 { margin: 0 0 10px; font-weight: 500; font-size: 36px; line-height: 1.15; letter-spacing: -0.01em; }
  .intro p { margin: 0; font-size: 16px; line-height: 1.6; color: var(--ink-2); max-width: 560px; }

  .q-row { display: flex; justify-content: flex-end; }
  .q { max-width: 560px; background: var(--accent); color: var(--surface); padding: 14px 18px; border-radius: 16px 16px 4px 16px; font-size: 15px; line-height: 1.5; white-space: pre-wrap; }

  .a { display: flex; gap: 14px; align-items: flex-start; }
  .avatar { flex: 0 0 auto; width: 32px; height: 32px; border-radius: 8px; border: 1px solid #C9CCD8; background: var(--surface); color: var(--accent); display: flex; align-items: center; justify-content: center; font-size: 13px; }
  .a-body { flex: 1 1 auto; min-width: 0; display: flex; flex-direction: column; gap: 16px; }
  .answer { font-size: 17px; line-height: 1.65; color: #1E2026; display: flex; flex-direction: column; gap: 12px; text-wrap: pretty; }
  .answer :global(p), .answer :global(ul), .answer :global(ol), .answer :global(h4) { margin: 0; }
  .answer :global(ul), .answer :global(ol) { padding-left: 22px; display: flex; flex-direction: column; gap: 6px; }
  .answer :global(h4) { font-family: var(--sans); font-size: 15px; font-weight: 600; }
  .answer :global(code) { font-family: var(--mono); font-size: 14px; background: var(--accent-soft); padding: 1px 5px; border-radius: 4px; }
  .answer.failed { border: 1px solid #E6C9A8; background: #FBF1E6; color: #6B3306; border-radius: 10px; padding: 12px 16px; font-family: var(--sans); font-size: 15px; }
  .steps { margin: 6px 0 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 4px; font-size: 14px; color: var(--muted); }
  .steps li { display: flex; gap: 8px; }
  .steps .mark { width: 14px; text-align: center; }
  .steps .current { color: var(--ink); }
  .steps .current .mark { animation: pulse 1.2s ease-in-out infinite; }
  .steps .warn { color: var(--warn); }
  @keyframes pulse { 50% { opacity: 0.3; } }
  @media (prefers-reduced-motion: reduce) { .steps .current .mark { animation: none; } }

  .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .btn { display: flex; align-items: center; gap: 8px; min-height: 40px; padding: 0 14px; border-radius: 8px; border: 1px solid #C9CCD8; background: var(--surface); color: var(--accent-dark); font-size: 14px; font-weight: 500; }
  .icon-btn { width: 40px; height: 40px; border-radius: 8px; border: 1px solid transparent; background: transparent; color: var(--muted); display: flex; align-items: center; justify-content: center; }
  .icon-btn:hover { border-color: #C9CCD8; }
  .hint { font-size: 12px; color: var(--muted); }

  .sources { border: 1px solid var(--line); border-radius: 12px; background: var(--surface); overflow: hidden; }
  .sources-head { padding: 12px 18px; border-bottom: 1px solid var(--line-2); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-size: 13px; color: var(--ink-2); }
  .sources-head b { color: var(--ink); font-weight: 600; }
  .src { padding: 16px 18px; border-bottom: 1px solid #ECECE5; display: flex; flex-direction: column; gap: 8px; }
  .src:last-child { border-bottom: 0; }
  .src-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 12px; }
  .ref { font-size: 13px; font-weight: 500; color: var(--accent-dark); }
  .title { font-size: 14px; font-weight: 500; }
  .score { margin-left: auto; font-size: 12px; color: var(--muted); }
  .src p { margin: 0; font-size: 15px; line-height: 1.6; color: #2A2D34; white-space: pre-wrap; }
  .src a { font-size: 13px; }

  aside { flex: 1 1 260px; display: flex; flex-direction: column; gap: 20px; }
  .card { border: 1px solid var(--line); border-radius: 12px; background: var(--surface); padding: 18px; display: flex; flex-direction: column; gap: 8px; }
  .card.plain { background: transparent; font-size: 13px; line-height: 1.55; color: var(--ink-2); gap: 10px; }
  .card h2 { margin: 0 0 4px; font-size: 14px; font-weight: 600; color: var(--ink); }
  .card p { margin: 0; }
  .example { text-align: left; min-height: 44px; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--line-2); background: var(--bg); font-size: 14px; color: #1E2026; }
  .example:hover:not(:disabled) { border-color: #C9CCD8; }

  .dock { position: sticky; bottom: 0; background: linear-gradient(rgba(244,244,239,0), var(--bg) 28px); padding-top: 28px; }
  .dock .wrap { padding-bottom: 20px; }
  .composer { max-width: 860px; display: flex; flex-direction: column; gap: 8px; }
  .notice { border: 1px solid #E6C9A8; background: #FBF1E6; color: #6B3306; border-radius: 10px; padding: 12px 16px; font-size: 14px; line-height: 1.5; }
  form { display: flex; gap: 10px; align-items: flex-end; background: var(--surface); border: 1px solid #C9CCD8; border-radius: 14px; padding: 10px 10px 10px 16px; box-shadow: 0 6px 24px rgba(20,22,27,0.06); }
  form:focus-within { border-color: var(--accent); }
  textarea { flex: 1 1 auto; min-width: 0; resize: none; border: 0; outline: none; background: transparent; font-size: 15px; line-height: 1.5; color: var(--ink); padding: 6px 0; }
  .send { flex: 0 0 auto; height: 44px; padding: 0 18px; border-radius: 10px; border: 0; background: var(--accent); color: var(--surface); font-size: 14px; font-weight: 500; display: flex; align-items: center; gap: 8px; }
  .send:disabled { background: #9A9CA3; }
  .foot { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px 16px; font-size: 12px; color: var(--muted); }
</style>
