// Separate data blocks keep the browser from materializing a gigabyte-long string.
// Only the blocks needed for the current operation are decoded.
const parsed = new Promise<void>(resolve => {
  if (document.readyState !== "loading") resolve()
  else document.addEventListener("DOMContentLoaded", () => resolve(), {once: true})
})

export async function binary(name: string, compressed = true): Promise<ArrayBuffer> {
  const id = "mm-" + name
  if (!document.getElementById(id)) await parsed
  const node = document.getElementById(id)
  if (!node?.textContent) throw new Error("Missing local data")
  const base64 = node.textContent
  const decode = (Uint8Array as unknown as {fromBase64?(s: string): Uint8Array<ArrayBuffer>}).fromBase64
  let bytes: Uint8Array<ArrayBuffer>
  if (decode) bytes = decode.call(Uint8Array, base64)
  else {
    const raw = atob(base64)
    bytes = new Uint8Array(raw.length)
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i)
  }
  if (!compressed) return bytes.buffer
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
  return new Response(stream).arrayBuffer()
}

export async function json<T>(name: string): Promise<T> {
  return JSON.parse(new TextDecoder().decode(await binary(name)))
}

export function cached<T>(load: () => Promise<T>) {
  let value: Promise<T> | undefined
  return () => value ??= load()
}

export const yieldFrame = () => new Promise<void>(r => setTimeout(r, 0))
