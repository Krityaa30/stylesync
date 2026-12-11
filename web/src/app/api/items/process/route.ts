import { NextResponse } from 'next/server'
import sharp from 'sharp'
import { createClient } from '@/lib/supabase/server'
import { downloadFromStorage, uploadToStorage, deleteFromStorage } from '@/lib/storage'
import { extractAttributes, generateProductImage, embedText, itemEmbedText } from '@/lib/gemini'
import { MAX_IMAGE_BYTES, sniffedImageType } from '@/lib/imageValidation'
import { rateLimit } from '@/lib/rateLimit'

// Vercel hobby tier caps server functions at 60s. Two tagging passes + generative
// extraction (nano banana) + embedding can add up, so we ask for the full window.
export const maxDuration = 60

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export async function POST(req: Request) {
  const supabase = await createClient()
  const {
    data: { user },
  } = await supabase.auth.getUser()
  if (!user) {
    return NextResponse.json({ error: 'Unauthorized' }, { status: 401 })
  }

  // --- Parse + validate body ---
  let body: { rawKey?: string; itemId?: string }
  try {
    body = await req.json()
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 })
  }
  const { rawKey, itemId } = body
  if (!rawKey || !itemId) {
    return NextResponse.json(
      { error: 'rawKey and itemId are required' },
      { status: 400 },
    )
  }
  if (!UUID_RE.test(itemId)) {
    return NextResponse.json({ error: 'Invalid itemId' }, { status: 400 })
  }
  // Defence in depth: enforce path prefix matches the authed user
  if (!rawKey.startsWith(`${user.id}/`)) {
    return NextResponse.json({ error: 'Forbidden' }, { status: 403 })
  }

  // Each upload fans out to a vision model, an image generation (the costly
  // part) and an embedding, so cap per-user volume like /api/recommend does.
  // Generous enough for a real closet-building batch (uploads run one by one).
  const rl = rateLimit(`items-process:${user.id}`, 30, 10 * 60_000)
  if (!rl.ok) {
    return NextResponse.json(
      { error: 'Too many uploads at once. Please wait a few minutes and try again.' },
      { status: 429, headers: { 'Retry-After': String(rl.retryAfter) } },
    )
  }

  try {
    // 1. Download the raw image from storage (server-side, service role)
    const rawImage = await downloadFromStorage(rawKey)

    // Validate what we actually got before spending compute on it: enforce a
    // size ceiling and confirm the bytes are a real image (magic-byte sniff),
    // so a spoofed content-type or oversized blob can't drive processing.
    if (rawImage.length > MAX_IMAGE_BYTES) {
      return NextResponse.json({ error: 'Image is too large' }, { status: 413 })
    }
    const mimeType = sniffedImageType(rawImage)
    if (!mimeType) {
      return NextResponse.json({ error: 'Unsupported or invalid image file' }, { status: 415 })
    }

    // 1b. Work on a downsized copy. Phone photos are 3-12 MB; sending them whole
    //     wastes free-tier tokens, slows every call, and a 15 MB upload would
    //     blow Gemini's ~20 MB inline-request limit once base64-encoded. 1280px
    //     is plenty for tagging. EXIF rotation is applied here too. If sharp
    //     can't decode it (some HEIC builds), carry on with the original bytes.
    let work: Buffer = rawImage
    let workType: string = mimeType
    try {
      work = await sharp(rawImage)
        .rotate()
        .resize({ width: 1280, height: 1280, fit: 'inside', withoutEnlargement: true })
        .jpeg({ quality: 85 })
        .toBuffer()
      workType = 'image/jpeg'
    } catch (e) {
      console.warn('items/process: could not downsize, using original:', e instanceof Error ? e.message : e)
    }

    // 2. Tag the RAW photo first. This doubles as the "is it clothing?" gate, and
    //    it runs BEFORE nano banana on purpose: generation is the expensive step
    //    (~$0.04/image), so a selfie or a photo of the cat must be rejected
    //    before we pay for it. The tagger prompt already focuses on the single
    //    main garment and ignores body/background. These tags are the fallback;
    //    step 3b re-tags the clean product shot when generation succeeds.
    const gateAttrs = await extractAttributes(work, workType)

    // Gate: if the vision model decided this isn't a wearable item, reject it and
    // remove the raw upload so a stray photo doesn't leave an orphan behind.
    if (!gateAttrs.is_clothing) {
      await deleteFromStorage([rawKey])
      return NextResponse.json(
        {
          error:
            gateAttrs.reject_reason ||
            "That doesn't look like a clothing item — try a clear photo of a single garment.",
          notClothing: true,
        },
        { status: 422 },
      )
    }

    // 3. Extraction: nano banana regenerates a clean product photo of the
    //    garment. It needs OPENROUTER_API_KEY — the free Gemini tier has no
    //    image-generation quota (429), so without that key we skip it outright
    //    and store the user's own photo (downsized, EXIF-rotated, as PNG). Same
    //    fallback if generation fails, so an upload never breaks over it.
    let cleanedImage: Buffer | null = null
    let generated = false
    if (process.env.OPENROUTER_API_KEY) {
      try {
        cleanedImage = await generateProductImage(work, workType)
        generated = true
      } catch (e) {
        console.warn(
          'nano banana extraction failed, using raw photo:',
          e instanceof Error ? e.message : e,
        )
      }
    }
    if (!cleanedImage) cleanedImage = await sharp(work).rotate().png().toBuffer()

    // 3b. Re-tag the clean product shot. With the body, background and stray
    //     garments (e.g. leggings) gone, the tagger reads the garment far more
    //     accurately — this is what fixes as-worn mislabels like a paisley
    //     kurti coming back as a plain "Top". Only worth it when generation
    //     actually produced a new image (the fallback IS the raw photo we just
    //     tagged). Best-effort: any failure keeps the raw-photo tags. The
    //     clothing gate already passed, so if this pass says "not clothing"
    //     (a generation glitch, not a junk upload) we keep the raw tags too.
    let attrs = gateAttrs
    if (generated) {
      try {
        const refined = await extractAttributes(cleanedImage, 'image/png')
        if (refined.is_clothing) attrs = refined
        else console.warn('items/process: cleaned image tagged not-clothing; keeping raw-photo tags')
      } catch (e) {
        console.warn(
          'items/process: re-tagging cleaned image failed, keeping raw-photo tags:',
          e instanceof Error ? e.message : e,
        )
      }
    }

    // 4. Upload the cleaned PNG to storage
    const cleanedKey = `${user.id}/cleaned/${itemId}.png`
    await uploadToStorage(cleanedKey, cleanedImage, 'image/png')

    // 5. Embed the garment's text description (768-dim, Gemini) — this is the
    // search vector. Best-effort: if it fails the item still saves and stays
    // searchable via its tags, just without semantic ranking.
    let embedding: number[] | null = null
    try {
      embedding = await embedText(itemEmbedText(attrs))
    } catch (e) {
      console.warn('items/process embedText failed (saving without vector):', e instanceof Error ? e.message : e)
    }

    // 6. Insert the row in the items table (RLS enforces user_id == auth.uid()).
    // is_clothing/reject_reason are gate signals, not columns — drop them.
    const { is_clothing: _ic, reject_reason: _rr, ...cols } = attrs
    const base = {
      id: itemId,
      user_id: user.id,
      raw_image_key: rawKey,
      cleaned_image_key: cleanedKey,
      ...cols,
    }
    let { error: insertError } = await supabase.from('items').insert({ ...base, embedding })
    // If the embedding is present but the row won't take it (e.g. the 768-dim
    // migration hasn't been applied yet), don't lose the upload — retry without
    // the vector rather than fail the user.
    if (insertError && embedding) {
      console.warn('insert with embedding failed, retrying without vector:', insertError.message)
      ;({ error: insertError } = await supabase.from('items').insert({ ...base, embedding: null }))
    }
    if (insertError) {
      console.error('items/process DB insert error:', insertError)
      return NextResponse.json({ error: 'Could not save item' }, { status: 500 })
    }

    return NextResponse.json({ itemId, ok: true })
  } catch (err) {
    console.error('items/process error:', err)
    return NextResponse.json({ error: 'Could not process image' }, { status: 500 })
  }
}