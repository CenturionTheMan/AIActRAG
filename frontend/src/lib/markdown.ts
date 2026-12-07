// shortcut: covers what Gemini usually emits (paragraphs, bullets, numbered lists, headings, bold, italic, code); swap for a markdown lib if answers need tables or links
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

const inline = (s: string) =>
  esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*/g, '$1<em>$2</em>')

/** Markdown to safe HTML: everything is escaped before tags are added. */
export function markdown(src: string): string {
  const out: string[] = []
  let list: 'ul' | 'ol' | null = null
  const close = () => { if (list) { out.push(`</${list}>`); list = null } }
  for (const block of src.trim().split(/\n{2,}/)) {
    for (const line of block.split('\n')) {
      const item = line.match(/^\s*(?:([-*+])|\d+[.)])\s+(.*)/)
      if (item) {
        const tag = item[1] ? 'ul' : 'ol'
        if (list !== tag) { close(); out.push(`<${tag}>`); list = tag }
        out.push(`<li>${inline(item[2])}</li>`)
        continue
      }
      close()
      const h = line.match(/^#{1,6}\s+(.*)/)
      if (h) out.push(`<h4>${inline(h[1])}</h4>`)
      else if (line.trim()) out.push(`<p>${inline(line)}</p>`)
    }
  }
  close()
  return out.join('')
}
