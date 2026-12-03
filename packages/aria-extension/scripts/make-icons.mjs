// Writes plain ARIA-yellow square icons with an ink "A" bar (no dependencies). Replace public/icons/*.png with real artwork before the store.
import { deflateSync } from "node:zlib";
import { mkdirSync, writeFileSync } from "node:fs";
const crcT = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = (b) => { let c = 0xffffffff; for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (t, d) => { const l = Buffer.alloc(4); l.writeUInt32BE(d.length); const td = Buffer.concat([Buffer.from(t), d]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([l, td, c]); };
function png(n) {
  const raw = Buffer.alloc((n * 4 + 1) * n);
  for (let y = 0; y < n; y++) {
    raw[y * (n * 4 + 1)] = 0;
    for (let x = 0; x < n; x++) {
      const bar = y > n * 0.62 && y < n * 0.78 && x > n * 0.2 && x < n * 0.8, leg = y > n * 0.22 && Math.abs(x - n / 2) < (y - n * 0.2) * 0.45 + 0.5 && Math.abs(x - n / 2) > (y - n * 0.2) * 0.45 - n * 0.14;
      const ink = bar || (leg && y < n * 0.85);
      const o = y * (n * 4 + 1) + 1 + x * 4;
      raw.set(ink ? [0x20, 0x21, 0x1d, 255] : [0xef, 0xb9, 0x28, 255], o);
    }
  }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(n, 0); ihdr.writeUInt32BE(n, 4); ihdr[8] = 8; ihdr[9] = 6;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
mkdirSync(new URL("../public/icons/", import.meta.url), { recursive: true });
for (const n of [16, 48, 128]) writeFileSync(new URL(`../public/icons/${n}.png`, import.meta.url), png(n));
