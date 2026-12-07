<script lang="ts">
  import { slide } from 'svelte/transition'
  import type { Quota } from './types.ts'

  let { quota, repoUrl }: { quota: Quota | null; repoUrl: string } = $props()

  const EURLEX = 'https://eur-lex.europa.eu/eli/reg/2024/1689/oj'
  let userMax = $derived(quota?.user_max ?? 10)
  let globalMax = $derived(quota?.global_max ?? 450)

  let faqs = $derived([
    { q: 'What is this tool?', a: 'A chat assistant for the EU Artificial Intelligence Act. When you ask a question, it first finds the most relevant passages of the regulation, then an LLM writes an answer based on those passages and cites them.' },
    { q: 'What does "Show sources" do?', a: 'It lists the exact passages retrieved for your question - article, recital or annex point - with their similarity score and a link to EUR-Lex. Use it to check whether the answer is backed by the text.' },
    { q: 'Can I rely on the answers?', a: 'No. The model can make mistakes and the retrieval step can miss relevant provisions. Answers are for orientation only and are not legal advice.' },
    { q: 'Why is there a daily limit?', a: `Every question uses a shared LLM quota. Each visitor gets ${userMax} questions per day, and all visitors share a common pool of ${globalMax} questions per day. Both counters reset at midnight Pacific time.` },
    { q: 'How do you count my requests without an account?', a: 'By IP address, held only in server memory for the current day. Nothing is written to disk and the counters are cleared every day.' },
    { q: 'Do you store my questions?', a: 'There are no accounts and conversations are not logged. I do not collect your data, but questions are sent to the LLM provider (Google Gemini) to generate the answer, and Google may use these prompts to train its models. Do not enter personal or confidential information.' },
    { q: 'Is the code open source?', a: 'Yes. The full pipeline - XML parsing, chunking, retrieval and this interface - is in the public repository.' },
  ])
  let open = $state(0)
</script>

<main class="wrap">
  <section class="hero">
    <div class="hero-text">
      <span class="mono kicker">About this tool</span>
      <h1 class="serif">Questions about the AI Act, answered from its own text.</h1>
      <p>A retrieval-augmented assistant that searches the official English text of Regulation (EU) 2024/1689 and answers with citations to the articles it used.</p>
    </div>
    <div class="links">
      <a href="#/" class="primary">Start asking <span aria-hidden="true">→</span></a>
      <a href={repoUrl} class="secondary">Source code repository <span class="mono">GitHub</span></a>
    </div>
  </section>

  <section aria-labelledby="disc" class="disc">
    <h2 id="disc" class="serif">This is not legal advice.</h2>
    <div>
      <p>Answers are produced by a large language model. It can misread an article, miss an exception, mix up dates or cite the wrong provision. Treat every answer as a starting point and check the cited text yourself.</p>
      <p>Nothing on this site creates a lawyer-client relationship. For decisions about your own obligations under the AI Act, consult a qualified lawyer.</p>
    </div>
  </section>

  <section class="split">
    <h2 class="serif">FAQ</h2>
    <div class="faq">
      {#each faqs as f, i}
        <div class="faq-item">
          <button type="button" aria-expanded={open === i} onclick={() => (open = open === i ? -1 : i)}>
            {f.q}<span aria-hidden="true" class="mono">{open === i ? '-' : '+'}</span>
          </button>
          {#if open === i}<p transition:slide={{ duration: 250 }}>{f.a}</p>{/if}
        </div>
      {/each}
    </div>
  </section>

  <section class="split">
    <h2 class="serif">Legal information</h2>
    <div class="grid">
      <div class="card">
        <h3>Source of the text</h3>
        <p>Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 (Artificial Intelligence Act), English version, taken from <a href={EURLEX}>EUR-Lex</a>. © European Union, 1998-2026. Reused under the EUR-Lex legal notice.</p>
      </div>
      <div class="card">
        <h3>Only the Official Journal is authentic</h3>
        <p>Only the text published in the Official Journal of the European Union is legally binding. Passages shown here are a working copy and may lag behind corrigenda or amendments.</p>
      </div>
      <div class="card">
        <h3>How the text is transformed</h3>
        <p>The official XML is parsed into recitals, articles, paragraphs and annex points. Each piece is stored with its number and title, converted to embeddings and searched by similarity. The wording itself is not edited, but split passages can lose context from the surrounding text.</p>
      </div>
      <div class="card">
        <h3>No affiliation</h3>
        <p>This is an independent project. It is not affiliated with, endorsed by or operated on behalf of the European Union or any of its institutions.</p>
      </div>
    </div>
  </section>

  <footer>
    <span>No accounts. No conversation logs. Google may use prompts for training.</span>
    <div><a href="https://michaldziedziak.com">Made by Michał Dziedziak</a><a href={repoUrl}>Repository</a><a href={EURLEX}>AI Act on EUR-Lex</a></div>
  </footer>
</main>

<style>
  main { width: 100%; padding-top: 56px; padding-bottom: 72px; display: flex; flex-direction: column; gap: 56px; }
  .hero { display: flex; flex-wrap: wrap; gap: 32px 64px; align-items: flex-end; }
  .hero-text { flex: 999 1 560px; min-width: 0; display: flex; flex-direction: column; gap: 14px; }
  .kicker { font-size: 13px; color: var(--accent-dark); }
  h1 { margin: 0; font-weight: 500; font-size: 44px; line-height: 1.12; letter-spacing: -0.01em; text-wrap: balance; }
  .hero-text p { margin: 0; font-size: 17px; line-height: 1.6; color: var(--ink-2); max-width: 640px; }
  .links { flex: 1 1 280px; display: flex; flex-direction: column; gap: 10px; }
  .links a { display: flex; align-items: center; justify-content: space-between; gap: 12px; min-height: 52px; padding: 0 18px; border-radius: 10px; text-decoration: none; font-size: 15px; font-weight: 500; }
  .primary { background: var(--accent); color: var(--surface); }
  .primary:hover { background: var(--accent-dark); color: var(--surface); }
  .secondary { border: 1px solid #C9CCD8; background: var(--surface); color: var(--ink); }
  .secondary .mono { font-size: 12px; color: var(--muted); }

  .disc { background: var(--ink); color: #ECECE6; border-radius: 16px; padding: 32px; display: flex; flex-wrap: wrap; gap: 20px 48px; }
  .disc h2 { margin: 0; flex: 1 1 240px; font-weight: 500; font-size: 26px; line-height: 1.25; color: var(--surface); }
  .disc div { flex: 999 1 480px; display: flex; flex-direction: column; gap: 12px; font-size: 15px; line-height: 1.65; }
  .disc p { margin: 0; }

  .split { display: flex; flex-wrap: wrap; gap: 32px 64px; align-items: flex-start; }
  .split > h2 { margin: 0; flex: 1 1 240px; font-weight: 500; font-size: 30px; }
  .faq { flex: 999 1 560px; min-width: 0; border-top: 1px solid var(--line); }
  .faq-item { border-bottom: 1px solid var(--line); }
  .faq-item button { width: 100%; min-height: 60px; padding: 16px 0; border: 0; background: transparent; display: flex; justify-content: space-between; align-items: center; gap: 16px; text-align: left; font-size: 17px; font-weight: 500; color: var(--ink); }
  .faq-item button span { flex: 0 0 auto; font-size: 18px; color: var(--accent); }
  .faq-item p { margin: 0 0 20px; max-width: 680px; font-size: 15px; line-height: 1.65; color: var(--ink-2); }

  .grid { flex: 999 1 560px; min-width: 0; display: grid; grid-template-columns: repeat(auto-fit, minmax(min(280px, 100%), 1fr)); gap: 16px; }
  .card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 22px; display: flex; flex-direction: column; gap: 10px; }
  .card h3 { margin: 0; font-size: 15px; font-weight: 600; }
  .card p { margin: 0; font-size: 14px; line-height: 1.6; color: var(--ink-2); }

  footer { border-top: 1px solid var(--line); padding-top: 24px; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; font-size: 13px; color: var(--muted); }
  footer div { display: flex; gap: 20px; }
</style>
