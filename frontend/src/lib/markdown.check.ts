// Self-check: node --experimental-strip-types src/lib/markdown.check.ts
import assert from 'node:assert/strict'
import { markdown } from './markdown.ts'

assert.equal(markdown('Hi **there** and *you*'), '<p>Hi <strong>there</strong> and <em>you</em></p>')
assert.equal(markdown('<script>x</script>'), '<p>&lt;script&gt;x&lt;/script&gt;</p>')
assert.equal(markdown('Intro:\n* one\n* two\n\n1. a\n2. b'), '<p>Intro:</p><ul><li>one</li><li>two</li></ul><ol><li>a</li><li>b</li></ol>')
assert.equal(markdown('## Title\ntext'), '<h4>Title</h4><p>text</p>')
console.log('markdown ok')
