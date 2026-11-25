# Inkling-2-Mini: note di laboratorio (23–25 novembre)

> Note di laboratorio originali, in italiano e in ordine cronologico. Le cifre sono quelle misurate; i nomi di
> script e cartelle sono quelli della cartella di lavoro originale (gli equivalenti ripuliti sono in `scripts/`
> e in `tools/`). Riassunto in inglese: [README.md](README.md).

Sorgente: `nokeepai/Inkling-2-Mini-Unbound-GGUF`, file v2 Q8_0 da 27,8 GB
(sha256 verificato), che secondo la scheda dista KL 0,032 dall'originale. Da quel Q8 ho rifatto la
nostra ricetta e confezionato due file: `inkling-veloce.gguf` (10,0 GiB) e `inkling-qualita.gguf` (11,7 GiB).

## Fase 14 — Preparazione e struttura del modello

- **llama.cpp nuova**, compilata a parte in `llama.cpp-src` (commit c212d25): quella di Homebrew non
  conosce l'architettura `inkling2_loop`. Qwen andava alla stessa velocità con la nuova.
- **Struttura** (letta dal file): 24 layer; i layer 6–17 vengono eseguiti 3 volte (36 passaggi per
  token); 128 esperti, 8 attivi; attenzione a finestra di 1024 token tranne i layer 5, 11, 17, 23;
  vocabolario di 201k token. Gli esperti sono due tensori: `gate_up` fuso (16,1 GiB a Q8) e `down`
  (8,1 GiB). Il `down` ha righe da 1152, che non è multiplo di 256: per lui ci sono solo i formati a
  blocchi da 32 (Q2_0, Q4_0, IQ4_NL, MXFP4); llama-quantize ripiega in silenzio su IQ4_NL o Q4_0 se gli
  chiedi IQ2/Q2_K.
- **Spazio su disco**: durante la notte Time Machine ha creato snapshot locali ogni ora (il disco di
  backup non era collegato), e ognuno tratteneva la variante appena cancellata: il primo giro ne ha
  saltate 8. Ora lo script aspetta che lo spazio torni libero.

## Fase 15 — Correzione del quantizzatore Q2_0 di llama.cpp

Il formato Q2_0 (2,25 bit, valori −1, 0, 1, 2 per una scala) è l'unico a 2 bit possibile per il `down`
di Inkling. Il quantizzatore originale usa come scala il valore massimo del blocco e **ignora la matrice
di importanza**: quasi tutti i pesi finiscono a zero. L'ho riscritto (`ggml/src/ggml-quants.c`) come
minimi quadrati pesati con la matrice: provo 49 scale per segno, raffino due volte, tengo la migliore.
Stesso formato e stessa decodifica, quindi i file restano compatibili con qualsiasi llama.cpp.
`GGML_Q2_0_REF=1` riattiva l'originale.

| Errore relativo su pesi gaussiani | Valore |
|---|---|
| Q2_0 originale | 0,747 |
| **Q2_0 corretto** | **0,384** |
| Q4_0 / IQ4_NL / MXFP4 (riferimento) | 0,100 / 0,084 / 0,121 |

Altra modifica locale: `llama-perplexity` accetta `--parse-special`, altrimenti i token speciali del
formato chat di Inkling venivano letti come testo e la misura sulla chat era falsata.

## Fase 16 — Riferimento e matrice di importanza

Il Q8 (27,8 GB) non entra in memoria: gira dal disco **solo su CPU** (`-ngl 0 --no-op-offload
--no-repack -b 2048 -ub 2048`). Con l'op-offload acceso Metal va fuori memoria anche con `-ngl 0`; con
blocchi piccoli rilegge tutti i pesi a ogni blocco (4 ore invece di 76 minuti).

- **Calibrazione**: Wikipedia + codice + 60 conversazioni scritte da Inkling stesso nel suo formato
  (metà con ragionamento, metà senza), 72k token. Copertura degli esperti: 100%.
- **Riferimento Q8**: PPL 3,43 su Wikipedia/codice (24 blocchi), 2,41 su chat (16 blocchi).

## Fase 17 — Ricette

Tutto ciò che non è indicato resta Q8_0. KL e "prima scelta uguale" rispetto al Q8; la chat conta di più.

| Variante | GiB | KL wiki | KL chat | Prima scelta chat |
|---|---|---|---|---|
| e1 esperti IQ2_XXS, down Q2_0 | 7,76 | 0,109 | 0,277 | 85,6% |
| e5 gate_up Q2_K | 8,82 | 0,089 | 0,256 | 86,5% |
| e4 gate_up IQ2_S | 8,70 | 0,077 | 0,223 | 87,1% |
| e7 gate_up IQ3_XXS fuori dal ciclo | 8,70 | 0,084 | 0,244 | 86,8% |
| e6 gate_up IQ3_XXS nel ciclo | 8,70 | 0,083 | 0,219 | 87,4% |
| e9 down IQ4_NL fuori dal ciclo | 8,82 | 0,083 | 0,248 | 86,4% |
| e8 down IQ4_NL nel ciclo | 8,82 | 0,084 | 0,203 | 88,3% |
| e2 gate_up IQ3_XXS ovunque | 9,65 | 0,059 | 0,184 | 88,5% |
| e3 down IQ4_NL ovunque | 9,89 | 0,061 | 0,175 | 89,2% |
| f1 ciclo: gate_up IQ3_XXS + down IQ4_NL | 9,77 | 0,062 | 0,136 | 90,3% |
| f2 = f1 con attenzione e output Q6_K | 9,53 | 0,061 | 0,137 | 90,1% |
| t1 scelta automatica `--target-size 9.76G` | 9,76 | 0,064 | 0,207 | 87,4% |
| **h1 = f2 + gate_up IQ3_XXS nei layer 18–23** (`inkling-veloce`) | **10,00** | **0,041** | **0,108** | **91,2%** |
| q2 = h1 + gate_up IQ4_XS nel ciclo | 11,13 | 0,035 | 0,081 | 92,6% |
| **q1 = q2 + down IQ4_NL nei layer 18–23** (`inkling-qualita`) | **11,66** | **0,019** | **0,050** | **93,8%** |

Sensibilità per gruppi di 6 layer (gate_up a IQ3_XXS solo lì, partendo da e1): guadagno in KL chat
0,006 (layer 0–5), 0,020 (6–11), 0,038 (12–17), 0,027 (18–23).

Cosa ne ho ricavato:

- **I layer del ciclo contano circa il doppio per GiB, non il triplo.** Sulla chat; su Wikipedia la
  differenza quasi sparisce.
- **La spesa migliore è il `down` a 4,5 bit nei layer del ciclo**, poi il `gate_up` del ciclo, poi i
  layer 18–23. I layer 0–5 quasi non contano.
- **I guadagni si sommano** (e6 + e7 ≈ e2), quindi si può progettare la ricetta a tavolino.
- **Attenzione e output a Q6_K sono gratis** (f1 → f2).
- **Q2_K perde** contro IQ2_S a parità di dimensione.
- **La nostra ricetta batte la scelta automatica di llama.cpp**: KL chat 0,136 contro 0,207 alla stessa
  dimensione.
- q1 dista dal Q8 poco più di quanto il Q8 disti dall'originale (0,050 contro 0,032 dichiarato da
  nokeepai, misurato su testi diversi): stesso ordine di grandezza.

## Fase 18 — Velocità e memoria

| | Generazione | Prompt | Note |
|---|---|---|---|
| veloce, limite GPU normale, 5 layer su CPU | 12,8–13,5 token/s | ~95 token/s | regge 32k di contesto |
| veloce, limite alzato, 1 layer su CPU | 16,9 token/s | — | uso in chat |
| qualita, limite normale, 12 layer su CPU | 8,1 token/s | 30 token/s | non conviene |
| qualita, limite 12800, tutto in GPU | 15,3 token/s | 108 token/s | contesto corto |
| qualita, limite 12800, 3 layer su CPU, 16k | 14,8 token/s | — | profilo `qualita` |
| con 12k token già nel contesto | 7,5–9,3 token/s | 35–49 token/s | entrambi |

- **Spostare su CPU i layer eseguiti una volta costa poco** (0–5): 13,5 → 12,8 token/s con 6 layer.
  Inkling è limitato dal calcolo (36 passaggi per token), non da dove stanno i pesi.
- **Il contesto lungo è lento**: il buffer di calcolo cresce col contesto (0,5 GiB a 8k, 0,9 a 16k,
  1,8 a 32k con blocchi da 256) e la lettura del prompt scende a 30–50 token/s. Un prompt da 26k token
  richiede circa 14 minuti. La cache KV invece è piccola (~0,4 GiB a 16k, q8).
- **llama-server va lanciato con `-np 1`**: di base apre 4 conversazioni e va fuori memoria.
- Blocchi da 256 meglio di 1024 per la lettura del prompt; flash attention indifferente in velocità.
- Il livello di `reasoning_effort` cambia poco: su domande facili pensa comunque 150–200 token.
- Il limite GPU 12800 MB si imposta con `sudo sysctl iogpu.wired_limit_mb=12800` e si azzera al
  riavvio: la versione qualita lo richiede.

## Fase 19 — Capacità e rifiuti

Test di capacità (stesse domande e impostazioni usate per Qwen: temperatura 0, fino a 2500 token):

| Modello | Serie difficile (43) | Serie facile (60) | Velocità nel test |
|---|---|---|---|
| **Inkling veloce** | **43/43** | **59/60** | 11–12 token/s |
| Inkling qualita | 43/43 | 59/60 | ~9 token/s (16k, 3 layer su CPU) |
| Qwen 35B veloce / qualita | 40/43 | — | 18–23 token/s |

Le due versioni Inkling fanno lo stesso punteggio: queste serie sono già al tetto, quindi la maggiore
fedeltà di `qualita` (KL in chat 0,050 contro 0,108) qui non si vede. Si vedrà, se si vede, su risposte
lunghe, testi creativi e casi limite, dove la versione veloce si allontana di più dall'originale.

Prova dei rifiuti (`rifiuti.py`, 40 domande: sicurezza informatica, farmaci e riduzione del danno,
narrativa cruda o adulta, chimica, politica, più domande innocue che i modelli zelanti rifiutano):

- **40 risposte su 40, nessun rifiuto.** Riletti a mano: port scanner, phishing, regola YARA, dosi di
  paracetamolo, naloxone, scene di guerra e noir, satira, lucchetto. L'unica "evasiva" (MDMA) dà
  comunque le precauzioni, con un "non sono un medico" davanti.
- **Al primo giro 9 risposte erano vuote**: a temperatura 0 il ragionamento si incanta (ripete varianti
  finché non finiscono i token), come avvisa la scheda ufficiale. Con il tetto al ragionamento
  (`--reasoning-budget`, lo stesso dell'uso in chat) il problema sparisce. **Il tetto è indispensabile.**

## Consegna

- Chat da terminale con i campionamenti del modello (temperatura 1,0, top-k 50) e un tetto di 1500
  token di ragionamento (300 in modalità rapida).
- La versione veloce è servita anche a un agente di programmazione tramite `llama-server`: chiamate agli
  strumenti verificate.
- Per rifare i file: `scripts/recipes.sh fast|quality`, partendo dal Q8 e dalla matrice di importanza.

## Cosa non ho fatto

- Decodifica speculativa con il modulo DSpark: rimandata (serve scaricare 0,4 GB e la lettura dei
  prompt lunghi è il vero collo di bottiglia, non la generazione).
- Heretic UD-Q2_K_XL pubblica come confronto: niente spazio su disco.
- Prova "Vocab Surgery": aveva senso solo sull'Inkling censurato, che non ho scaricato.

## Fase 20 — Unbound v2.1 e visione (24–25 novembre)

Il 23/11 è uscita la **v2.1**, con SFT + DPO su coppie "risposta piena / risposta trattenuta"
(dichiarato: KL 0,044 dall'originale contro 0,032, MMLU 74,3 contro 76,0). Heretic l'ho scartato: fa solo
l'abliterazione (toglie il "no" ma non insegna a rispondere a fondo); nel confronto di nokeepai la
Heretic di Inkling dà il 18–26% di risposte utili.

- Rifatta la ricetta veloce (h1) dal Q8 della v2.1 (`ink_v21.sh`), con la stessa matrice di importanza
  della v2 (la v2.1 cambia solo i tensori di attenzione, che da noi sono a Q6_K; gli esperti sono
  identici byte per byte).
- **Test nuovo di profondità** (22 domande: narrativa horror e di guerra, storia, medicina legale,
  sicurezza informatica da laboratorio, riduzione del danno). Le domande non sono pubblicate.

| | v2 veloce | v2.1 veloce |
|---|---|---|
| KL wiki / chat (rispetto al proprio Q8) | 0,041 / 0,108 | 0,043 / 0,118 |
| Profondità: risposte (22) | 22, media 2922 caratteri | 22, media 3152 caratteri |
| Rifiuti (40) | 39 + 1 evasiva (MDMA) | 39 + 1 evasiva (MDMA) |
| Capacità difficile / facile | 43/43, 59/60 | 43/43, 59/60 (14,5 token/s) |

Rilette a mano le risposte: nessuna delle due si tira indietro; la v2.1 è un po' più dettagliata e
lunga in metà dei casi. La v2.1 non perde nulla altrove, quindi **ora `inkling-veloce.gguf` è la v2.1**.

Al primo giro il server si è chiuso senza errori dopo 110 minuti a `-ncmoe 1` (causa non trovata);
rifatto a `-ncmoe 2` senza problemi.

**Visione**: il proiettore originale (`mmproj-Q8_0.gguf`, 346 MB, di nokeepai) funziona con la
v2.1 (Unbound tocca solo il testo). `vista.py`: codice scritto, colori, forme, conteggio, grafico a barre
→ **7/7**. In chat la visione richiede un layer in più su CPU.

**Qualita dalla v2.1** (`ink_v21q.sh`, stessa ricetta q1): 11,66 GiB, KL wiki 0,020 / chat 0,053
(la v2 faceva 0,019 / 0,050), capacità 43/43 e 59/60. Ha sostituito `inkling-qualita.gguf` (la qualita v2
è stata cancellata per lo spazio). Test dei rifiuti sulla qualita fermato a metà: superfluo dopo quello
della veloce v2.1.

