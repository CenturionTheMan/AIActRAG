<script lang="ts">
  import { onMount } from 'svelte'
  import Chat from './lib/Chat.svelte'
  import About from './lib/About.svelte'
  import type { Quota } from './lib/types.ts'

  const REPO_URL = 'https://github.com/CenturionTheMan/AIActRAG'
  const PORTFOLIO_URL = 'https://michaldziedziak.com'

  let route = $state(location.hash)
  let quota = $state<Quota | null>(null)

  async function loadQuota() {
    try {
      const r = await fetch('/quota')
      if (r.ok) quota = await r.json()
    } catch {}  // quota bars are informational; the chat still works without them
  }

  onMount(() => {
    loadQuota()
    const onHash = () => { route = location.hash; scrollTo(0, 0) }
    addEventListener('hashchange', onHash)
    return () => removeEventListener('hashchange', onHash)
  })

  const pct = (a: number, b: number) => Math.min(100, Math.round((a / b) * 100)) + '%'
  const color = (a: number, b: number) => (a / b >= 0.9 ? 'var(--warn)' : 'var(--accent)')
  let about = $derived(route === '#/about')
</script>

<div class="page">
  <header>
    <div class="wrap bar">
      <a href="#/" class="brand">
        <span class="logo mono">§</span>
        <span class="brand-text"><b>AI Act Assistant</b><small>Regulation (EU) 2024/1689</small></span>
      </a>
      <nav>
        <a href="#/" class:active={!about}>Chat</a>
        <a href="#/about" class:active={about}>FAQ &amp; legal</a>
        <a href={REPO_URL}>Code</a>
        <a href={PORTFOLIO_URL} class="portfolio" title="About the author">Made by Michał ↗</a>
      </nav>
      {#if quota && !about}
        <div class="meters">
          {#each [['Your requests today', quota.user_used, quota.user_max], ['All users today', quota.global_used, quota.global_max]] as [string, number, number][] as [label, used, max]}
            <div class="meter">
              <div class="meter-head"><span>{label}</span><span class="mono" style:color={color(used, max)}>{used} / {max}</span></div>
              <div class="track"><div style:width={pct(used, max)} style:background={color(used, max)}></div></div>
            </div>
          {/each}
        </div>
      {/if}
    </div>
  </header>

  {#if about}
    <About {quota} repoUrl={REPO_URL} />
  {/if}
  <!-- kept mounted so an answer still arriving while the FAQ is open is not lost -->
  <div class="chat" hidden={about}>
    <Chat {quota} onAsked={loadQuota} />
  </div>
</div>

<style>
  /* no box of its own, so Chat's main still stretches inside .page and the input stays at the bottom */
  .chat:not([hidden]) { display: contents; }
  .page { min-height: 100vh; display: flex; flex-direction: column; }
  header { border-bottom: 1px solid var(--line); background: var(--surface); }
  .bar { padding-top: 14px; padding-bottom: 14px; display: flex; flex-wrap: wrap; align-items: center; gap: 16px 32px; }
  .brand { display: flex; align-items: center; gap: 10px; text-decoration: none; color: var(--ink); }
  .logo { width: 34px; height: 34px; border-radius: 8px; background: var(--accent); color: var(--surface); display: flex; align-items: center; justify-content: center; font-size: 13px; font-weight: 500; }
  .brand-text { display: flex; flex-direction: column; line-height: 1.15; }
  .brand-text b { font-weight: 600; font-size: 16px; }
  .brand-text small { font-size: 12px; color: var(--muted); }
  nav { display: flex; gap: 4px; flex: 1 1 auto; }
  nav a { padding: 10px 14px; border-radius: 8px; color: var(--ink-2); text-decoration: none; font-size: 14px; }
  nav a.portfolio { border: 1px solid #C9CCD8; background: var(--surface); }
  nav a { transition: background 0.2s, color 0.2s; }
  nav a.active { background: var(--accent-soft); color: var(--accent-dark); font-weight: 500; }
  .meters { display: flex; flex-wrap: wrap; gap: 20px; }
  .meter { display: flex; flex-direction: column; gap: 6px; min-width: 170px; }
  .meter-head { display: flex; justify-content: space-between; gap: 12px; font-size: 12px; color: var(--ink-2); }
  .meter-head .mono { font-weight: 500; }
  .track { height: 6px; border-radius: 3px; background: var(--line-2); overflow: hidden; }
  .track div { height: 6px; transition: width 0.4s ease; }
</style>
