// Maps a free-text styling prompt ("Rooftop dinner, 8pm — a little dressy") onto
// the canonical occasion vocabulary the rest of the system keys off.
//
// Why it matters: `occasion` is not just prompt flavour. /api/recommend uses it to
// top up candidates by TAG (items.occasions @> [occasion]), to scope which past
// skips count as negatives (taste.ts), and it's stored on the outfit row. Before
// this, any typed prompt without a quick chip went out as 'casual', so "job
// interview" pulled casual-tagged clothes and casual-scoped skips.
//
// Plain module (no 'use server', no server-only) so the client can call it.
// Values MUST stay inside the tagger vocabulary (closet/[id]/vocab.ts OCCASIONS),
// or the tag top-up matches nothing.

export const OCCASION_VALUES = [
  'casual',
  'work',
  'party',
  'formal',
  'gym',
  'travel',
  'ethnic',
  'date',
  'beach',
  'loungewear',
] as const

export type Occasion = (typeof OCCASION_VALUES)[number]

export function isOccasion(v: unknown): v is Occasion {
  return typeof v === 'string' && (OCCASION_VALUES as readonly string[]).includes(v)
}

// NOTE: the primary path is AI — /api/recommend asks the LLM to classify the
// prompt (lib/gemini.ts classifyOccasion). These keyword rules are only the
// fallback for when that call fails or times out, so a styling request never
// breaks over it.

// Checked IN ORDER — first match wins — so more specific intents sit above the
// broad ones: "work from home" must hit loungewear before work, "office party"
// must hit party before work, "dinner date" must hit date before party.
const RULES: [Occasion, RegExp][] = [
  ['loungewear', /\b(wfh|work(ing)? from home|lounge|loungewear|at home|stay(ing)? in|cozy|cosy|sleep|pyjama|pajama|netflix)\b/],
  ['gym', /\b(gym|work ?out|yoga|pilates|run|running|jog|jogging|training|hiit|sports?|tennis|badminton|cricket|football|trek|trekking|hike|hiking)\b/],
  ['ethnic', /\b(diwali|eid|puja|pooja|mehendi|mehndi|sangeet|haldi|shaadi|wedding|navratri|garba|holi|karwa|festive|festival|temple|traditional|ethnic|kurta|kurti|saree|sari|lehenga|sherwani)\b/],
  ['formal', /\b(interview|formal|black ?tie|gala|conference|presentation|pitch|ceremony|convocation|graduation|funeral|court)\b/],
  ['date', /\b(date|dates|anniversary|romantic|valentine'?s?)\b/],
  ['party', /\b(party|parties|club|clubbing|rooftop|drinks|bar|pub|cocktails?|birthday|night ?out|concert|gig|dressy|reception)\b/],
  ['beach', /\b(beach|pool|poolside|goa|resort|swim|swimming|island)\b/],
  ['travel', /\b(airport|flight|fly|flying|travel|travell?ing|trip|road ?trip|vacation|train|layover)\b/],
  ['work', /\b(office|work|workday|meeting|client|boardroom|corporate|business|standup|coworking)\b/],
  ['casual', /\b(brunch|coffee|cafe|errands?|mall|shopping|college|class|lecture|picnic|movie|hangout|hang out|casual|weekend)\b/],
]

/** Best-guess occasion for a typed prompt, or null when nothing matches. */
export function inferOccasion(text: string | null | undefined): Occasion | null {
  const t = (text ?? '').toLowerCase()
  if (!t.trim()) return null
  for (const [occasion, re] of RULES) {
    if (re.test(t)) return occasion
  }
  return null
}
