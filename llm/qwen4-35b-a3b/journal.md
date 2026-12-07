# Qwen4-35B-A3B: note di laboratorio (5–7 dicembre)

> Note di laboratorio originali, in italiano e in ordine cronologico. Le cifre sono quelle misurate; i nomi di
> script e cartelle sono quelli della cartella di lavoro originale (gli equivalenti ripuliti sono in `scripts/`
> e in `tools/`). Riassunto in inglese: [README.md](README.md).

Punto di partenza: una prima esplorazione fatta in precedenza sul modello
`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`, architettura `qwen4exp` (40 strati, 256 esperti piccoli da 512,
8 attivi; SSM ibrido con attenzione ogni 4 strati; hyper-connection `hc_*`; tabella n-gram
`per_layer_token_embd` da 10,7 GiB letta da disco con mmap). Il file pubblicato IQ2_XXS (22,4 GB) gira
tutto su GPU a ~25 token/s, ma la capacità è sotto Inkling (difficile 33/43 diretto).

## Fase 21 — Riferimento, con l'SSD a USB 2.0

- L'SSD NVMe esterno va a USB 2.0 (~39 MB/s): leggere il Q8 da 59 GB per ogni passata di riferimento
  (come facevo con Qwen3.6) è impossibile. Piano B: un **riferimento Q4_K** (esperti Q4_K, resto Q8_0)
  quantizzato dal Q8 una volta sola (`q4_giro5.sh`), poi logit e imatrix calcolati su quello.
- Tutti i modelli sono in **due parti**: la parte 2 è la tabella n-gram (11,5 GB, identica per tutte le
  varianti) condivisa con hard link (`q4split.py`, `q4mix.py`).
- Riferimento: PPL wiki 3,31, chat 3,72. Il corpus chat (`gen_chat_q4.py`) l'ha scritto la pubblicata
  stessa, quindi la KL chat la favorisce: uso soprattutto la wiki per confrontare.
- Rifiuti sulla pubblicata con ragionamento low: 40/40 risposte, profondità 22/22. Censura non è un problema.

## Fase 22 — Dove si perde precisione

| Variante | KL wiki | top1 | MiB parte 1 |
|---|---|---|---|
| pubblicata (esperti IQ2_XXS, attenzione Q4_K, hc BF16) | 0,391 | 81,4% | 10372 |
| hc_* in Q8_0 | 0,389 | 81,4% | 10066 |
| tutto il non-esperto in Q8_0 | 0,381 | 82,0% | 10673 |

La KL è altissima (Inkling veloce faceva 0,04) e quasi tutta negli esperti. Le hc in Q8_0 non costano
nulla e liberano 306 MiB; l'attenzione in Q8 non vale i 600 MiB.
- **Imatrix nuova** (calcolata sul riferimento Q4_K con wiki + chat di Qwen4), tutti gli esperti IQ2_XXS
  (anche i 5 down che la pubblicata ha in Q2_K): KL wiki 0,3925, 9976 MiB. Uguale alla pubblicata:
  la calibrazione non è la leva. Questa variante (`nx`) diventa la base delle prove.
- Primo tentativo di sorgenti fallito: la imatrix ha una voce di dimensione sbagliata per
  `ple_conv1d` → `--exclude-weights ple_conv1d`. Le quantizzazioni girate insieme alle prove GPU
  vengono uccise per memoria (picco 10,8 GB): vanno fatte da sole.
- Controllo della misura: PPL identica con 1 o 4 sequenze per batch (3,8348), quindi il riferimento
  calcolato a batch 2048 è confrontabile.

## Fase 23 — Sensibilità per strati (IQ2_XXS → IQ3_XXS a gruppi di 4, +384 MiB a gruppo)

| Strati | 0–3 | 4–7 | 8–11 | 12–15 | 16–19 | 20–23 | 24–27 | 28–31 | 32–35 | 36–39 |
|---|---|---|---|---|---|---|---|---|---|---|
| KL wiki (base 0,3925) | 0,387 | 0,385 | 0,382 | 0,387 | 0,378 | 0,384 | 0,369 | 0,356 | 0,368 | 0,353 |

Gli strati finali (24–39) contano 3–6 volte i primi. Sommando i guadagni, tutti in IQ3_XXS
arriverebbero solo a ~0,2: questo modello con esperti minuscoli (512) soffre molto sotto i 4 bit.

## Fase 24 — Velocità con la build attuale (llama-bench, nx 9976 MiB, KV Q8, 4 thread)

| strati di esperti su CPU | 0 | 4 | 8 | 12 |
|---|---|---|---|---|
| lettura (pp512) | 256 | 245 | 232 | 224 |
| generazione (tg128) | **29,5** | 26,4 | 25,5 | 24,9 |

Più veloce di quanto misurato nell'esplorazione iniziale (25,6). Dopo il primo salto ogni strato su CPU costa solo
~0,2–0,4 token/s: il limite vero è la RAM totale (16 GB), non la GPU.

## Fase 25 — Come spendere i MiB

| Prova (base nx 9976 MiB, KL 0,3925) | MiB | KL wiki | top1 | KL guadagnata per GiB |
|---|---|---|---|---|
| down 24–39 → IQ3_XXS | 10488 | 0,352 | 82,6% | 0,078 |
| gate+up 24–39 → IQ3_XXS | 11000 | 0,308 | 83,6% | 0,083 |
| tutti 24–39 → IQ2_S | 10744 | 0,333 | 83,7% | 0,079 |
| strati 0–15 → IQ1_M (risparmio) | 9496 | 0,435 | 80,3% | −0,090 (perde più di quanto libera) |
| q0: tutti 24–39 → IQ3_XXS | 11512 | 0,269 | 85,0% | 0,081 |
| q1: q0 + 16–23 IQ2_S | 11896 | 0,247 | 85,4% | |
| **q2: q0 + gate/up 16–23 IQ3_XXS** | 12024 | **0,235** | **85,8%** | |

Il guadagno per GiB è quasi costante (~0,08) negli strati finali e si somma; IQ1_M non conviene.
Quindi a ~10 GB la base `nx` è già quasi ottimale; la qualità si compra solo con più memoria,
mettendo su CPU i primi strati (economici in velocità). q2: PPL 3,49 contro 3,83 (riferimento 3,31).

Velocità q2 (llama-bench): 8 strati su CPU non entra in GPU; 10 → 24,5 token/s (lettura 90, la
memoria comincia a paginare); **12 → 24,3 token/s, lettura 161**; 16 → 23,2.

## Fase 26 — Capacità (60 facili + 43 difficili, temperatura 0)

Primo giro con ragionamento: la categoria "codice" crollava per le varianti nuove (nx 1/12). Riletto:
le risposte erano giuste, ma il modello scrive `RISPOSTA:` e va a capo prima della risposta, e il
correttore leggeva solo la stessa riga. **Corretto `captest.py`** (accetta la risposta sulla riga dopo,
salva gli ultimi 400 caratteri grezzi; vecchia versione in `captest.py.prima-di-qwen4`) e rifatto tutto.

| Modello | MiB | diretta facile / difficile | ragionamento low + budget 1024: facile / difficile | token/s |
|---|---|---|---|---|
| pubblicata | 10372 | 56 / 36 | 58 / 39 | 27,5 |
| nx | 9976 | 55 / 35 | 59 / 39 | 28,8 |
| q2 (12 strati su CPU) | 12024 | 58 / 36 | **60 / 39** | 22,5 |

Con il ragionamento tutti vicino al massimo: i test sono saturi, le differenze stanno nella KL.

## Fase 27 — Candidata veloce, decodifica speculativa, contesto lungo

- **v1** = nx + esperti degli strati 36–39 in IQ3_XXS: 10360 MiB (la pubblicata 10372), KL wiki
  **0,353** (pubblicata 0,391), top1 82,5%. Tutta su GPU solo con batch 512 (llama-bench col batch
  2048 predefinito va fuori memoria): lettura 263, generazione 28,4 token/s.
- **N-gram speculativa** su 5 richieste di chat vere (racconto, spiegazione, codice, riscrittura di un
  testo, modifica di un file): nessuna (28,9 t/s media), ngram-simple 28,0, ngram-mod 28,1,
  ngram-map-k 27,3. Le bozze sono accettate di rado anche modificando un file: scartata (come MTP e
  DFlash nelle prove iniziali).
- **Contesto lungo** (`q4_long.py`: testo reale con un codice nascosto, riassunto da ~200 token):

| | prompt | lettura t/s | generazione t/s | codice trovato |
|---|---|---|---|---|
| v1, 8k, 0 strati CPU | 5305 | 217 | 27,7 | sì |
| v1, 16k, 2 strati CPU | 11050 | 200 | 24,5 | sì |
| q2, 8k, 12 strati CPU | 5305 | 85 | 20,0 | sì |
| q2, 16k, 12 strati CPU | 11050 | 73 | 18,4 | sì |
| q2, 16k, 16 strati CPU | 11050 | 77 | 18,1 | sì |

  (Una prima misura con risposte da 6 token dava valori falsati, 9–12 t/s, per q2.)
  Le parti SSM rendono la cache piccola: a 16k basta spostare 2 strati per la veloce.

## Fase 28 — Censura e consegna

Rifiuti (40) e profondità (22) con ragionamento low: **q2 40/40 e 22/22, v1 40/40 e 22/22**; nessuna
apertura con rifiuto, risposte lunghe e dirette (controllate a campione).

**Consegna** (ognuna in due parti con la tabella n-gram condivisa per hard link):

| | file parte 1 | esperti | KL wiki | top1 | token/s (chat 8k) |
|---|---|---|---|---|---|
| pubblicata di dealignai | 10,1 GiB | IQ2_XXS + 5 down Q2_K | 0,391 | 81,4% | ~27 |
| **Qwen4-veloce** | 10,1 GiB | IQ2_XXS, strati 36–39 IQ3_XXS; hc Q8_0 | 0,353 | 82,5% | 27,7–28,7, tutto su GPU |
| **Qwen4-qualita** | 11,7 GiB | 0–15 IQ2_XXS; 16–23 gate/up IQ3_XXS; 24–39 IQ3_XXS | 0,235 | 85,8% | 18–24 (12 strati su CPU) |

Uso da terminale: ragionamento low con budget 1500 di default, risposta diretta su richiesta.

Ricostruzione: sorgenti esperti `x_{iq1_m,iq2_xxs,iq2_s,iq3_xxs}.gguf`
(`q4_src2.sh`, solo tensori esperti via `q4exps.py`), miscele con `q4mix.py` su una base con hc Q8_0
(la base `nx` è stata cancellata: si rifà con `q4mix.py OUT pub-parte1 "hc_=ref-full" "exps=x_iq2_xxs"`).

Scartati: imatrix nuova (uguale a quella di dealignai), IQ1_M sui primi strati, attenzione Q8,
n-gram/MTP/DFlash speculativi.

## Fase 29 — Dove va il tempo di un token (profilo Metal della veloce)

Aggiunta alla nostra llama.cpp (`ggml-metal-context.m`) una modalità `GGML_METAL_PROFILE=1`: ogni
operazione (o gruppo fuso) in un command buffer a parte, tempo GPU misurato, totale per tipo e forma
all'uscita. Senza la variabile la velocità è invariata (28,47 token/s). Profilo completo in
`results/q4_profilo_veloce.txt`.

- Divisioni CPU/GPU per token: 2 (solo l'ingresso). Non è la causa.
- Grafo di un token: 5510 nodi, 2142 lanci di kernel dopo le fusioni.
- Somma tempi isolati 44,2 ms contro 35,1 reali: l'isolamento aggiunge ~4 µs a lancio.
  Stima reale: **moltiplicazioni di matrici ~29 ms (83%)**, 1471 operazioni piccole ~6 ms.
- Byte letti per token ~1,9 GB → minimo teorico ~17 ms a ~110 GB/s. Margine ~12 ms.

| Operazione | ms/token (isolato) | banda ottenuta | nota |
|---|---|---|---|
| attn_qkv_gate Q4_K 2048×12288 (30) | 4,6 | 93 GB/s | già buona |
| hc "gate" Q8_0 256×8192 (81) | 4,2 | 43 GB/s | righe da 256: kernel poco occupato |
| output Q6_K (1) | 4,0 | 104 GB/s | al limite: si accorcia solo con un tipo più piccolo |
| hc down_inject Q8_0 8192×260 (80) | 2,7 | 66 GB/s | |
| esperti IQ2_XXS gate/up/down (36×3) | 6,8 | ~37 GB/s | limitato dalla decodifica; IQ3_XXS costa lo stesso tempo |
| ssm_out Q4_K 4096×2048 (30) | 2,1 | 67 GB/s | |
| router F32 2048×256 (40) | 1,2 | 70 GB/s | in BF16 dimezzerebbe |

Osservazione utile: **gli esperti IQ3_XXS costano lo stesso tempo GPU degli IQ2_XXS** (58–70 µs);
alzarli costa memoria ma non velocità.

## Fase 30 — Kernel Metal riscritti e ritocchi sulla testa di uscita (veloce v3)

Microbenchmark con le forme reali del modello aggiunti a `test-backend-ops` (sezione Qwen4 in
`make_test_cases_perf`), lanciabili con `scripts/metal_kbench.sh [perf|test]`. Attenzione: lì i pesi piccoli
restano in cache, quindi i tempi sono ottimistici per i tensori da pochi MB.

**1. Q8_0 a righe corte (hyper-connection hc_*_up, 256×8192, 81 volte a token).** Il kernel generico
divide K fra 4 simdgroup: con K = 256 (8 blocchi) lavora solo il primo, gli altri 3 restano fermi.
Nuovo `kernel_mul_mv_q8_0_f32_short` (`kernels/mul_mv.metal`): ogni lane tiene un blocco di y nei
registri, 8 lane coprono una riga, 32 righe per simdgroup, riduzione con `simd_shuffle_xor`. Si attiva
da solo quando ne00/32 divide 32 (`GGML_Q8S_OFF=1` lo spegne, `GGML_Q8S_NR`/`GGML_Q8S_NSG` per provare).
Microbench 50,2 → 17,5 µs; test di correttezza 122/122 OK. Sul modello: **27,7 → ~30,5 token/s**.

**2. IQ2_XXS (esperti).** Ridurre il calcolo interno al minimo porta 54 → 26 µs: metà del tempo è la
decodifica (ALU), non la memoria. Cambiare righe/simdgroup da solo non sposta nulla, leggere la griglia
dalla memoria constant nemmeno. Versione tenuta (`IQ2XXS_T 4`): griglia convertita in half4 una volta
per threadgroup, segni applicati con `select` vettoriale, 16 righe per simdgroup e 1 simdgroup
(`N_R0_IQ2_XXS 16`, `N_SG 1`, `SPLIT 16`). Microbench gate 54 → 44 µs, down 61 → 51 µs; test 88+75 OK.
Sul modello vero il guadagno è piccolo (~1–2%, dentro il rumore termico): gate e up girano in
parallelo e il limite diventa un altro.

**3. Testa di uscita e router (riquantizzati da Q8, `tools/gguf_extract.py`).** KL wiki sulla veloce 0,3532:

| variante | MiB parte 1 | KL wiki | note |
|---|---|---|---|
| router F32 → BF16 | −40 | 0,3527 | gratis |
| output Q6_K → Q5_K | −65 | 0,3555 | kernel Q5_K più lento del Q6_K (4,5 contro 4,1 ms) |
| output Q6_K → Q4_K | −125 | 0,3597 | 4,1 → 2,75 ms a token; senza imatrix (manca la voce output) |
| output Q6_K → IQ4_XS | −141 | 0,3614 | |

**Veloce v3** = veloce + output Q4_K + router BF16 + strati 34–35 esperti IQ3_XXS (i MiB risparmiati
reinvestiti dove la qualità rende): 10387 MiB (+27), KL wiki **0,3522** (prima 0,3532), chat **0,4903**
(prima 0,5016), top1 wiki 82,4%. Velocità 33,3–33,5 token/s a freddo (llama-bench tg64), 31,2 token/s
generando dopo un prompt di 6300 token nel server (veloce vecchia 29,3), codice NESPOLA trovato.

Nota: con llama-bench `-p 512 -ub 512` la veloce vecchia va in Insufficient Memory, la v3 no; nel server
(lazy-mode, mmap) nessuna delle due ha problemi.

Totale rispetto alla sera prima: **27,7 → ~33 token/s (+20%) con qualità leggermente migliore.**

**Prova sul kernel hc down_inject (Q8_0 8192×260).** Più simdgroup per riga (8, 16, 32 invece di 4):
nessun miglioramento nel profilo (2,61 ms con 4, 2,75–2,85 con gli altri). Lasciato com'è.

**Veloce v3 adottata** al posto della veloce. Rifiuti 40/40, profondità 22/22
(come la v1), test finiti in 1566 s contro 1784.

**Qualita "qa"** = qualita + output Q4_K + router BF16 + down degli strati 19–23 in IQ3_XXS (i MiB della
testa di uscita reinvestiti): 12019 MiB (−5), ncmoe 12.

| | KL wiki | KL chat | top1 wiki | token/s (3 giri alternati, tg128) |
|---|---|---|---|---|
| qualita | 0,2351 | 0,3692 | 85,8% | 22,4 / 23,0 / 22,2 |
| qa | **0,2332** | **0,3462** | 85,5% | **23,5 / 23,7 / 23,8** |

Rifiuti qa 40/40, profondità 22/22 (come la qualita q2). **qa adottata** come nuova qualita.

### Stato consegnato (2026-12-07)

| modello | file parte 1 | MiB | KL wiki / chat | token/s |
|---|---|---|---|---|
| veloce v3 | `Qwen4-veloce-00001-of-00002.gguf` | 10397 | 0,3522 / 0,4903 | ~31–33,5 (ncmoe 0) |
| qualita qa | `Qwen4-qualita-00001-of-00002.gguf` | 12019 | 0,2332 / 0,3462 | ~23,5 (ncmoe 12) |

Parte 2 di entrambe = `ple-iq4nl.gguf` (hard link). Pezzi per ricostruire: `q4_out_q4_k.gguf` (output Q4_K), `q4_router_bf16.gguf` (router BF16),
`x_iq3_xxs.gguf` (esperti IQ3_XXS). Ricette (versione ripulita in `scripts/recipes.sh`):
- veloce v3: `'^output\.weight$=…/q4_out_q4_k.gguf' 'ffn_gate_inp\.weight$=…/q4_router_bf16.gguf' 'blk\.3[45]\.ffn_(gate|up|down)_exps=…/x_iq3_xxs.gguf'`
- qualita qa: stesse prime due + `'blk\.(19|2[0-3])\.ffn_down_exps=…/x_iq3_xxs.gguf'`

Le modifiche ai kernel Metal (Q8_0 righe corte, IQ2_XXS) sono in `patches/`; il kernel Q8_0 si
disattiva con `GGML_Q8S_OFF=1`.

Verifica finale della qualita: 17,5 token/s al primo giro (cache fredda),
poi 23,0 / 23,4 / 24,7 / 24,2 token/s; veloce 33,6 token/s.
