// Shapes returned by backend/api/main.py
export type Quota = { user_used: number; user_max: number; global_used: number; global_max: number }
export type Doc = { path: string; text: string; score: number; section_id: string }
export type Message =
  | { role: 'user'; message: string }
  | { role: 'model'; message: string; docs: Doc[]; open: boolean }
