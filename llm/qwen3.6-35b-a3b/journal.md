# Qwen3.6-35B-A3B: note di laboratorio

> Note di laboratorio originali, in italiano e in ordine cronologico. Le cifre sono quelle misurate; i nomi di
> script e cartelle sono quelli della cartella di lavoro originale. Riassunto in inglese: [README.md](README.md).

## Obiettivo

Far girare il meglio possibile un modello MoE da 35B su 16 GB di RAM, ispirandosi a
[ds4 / DwarfStar](https://github.com/antirez/ds4): comprimere molto gli esperti
(la quasi totalità dei pesi), tenere ad alta precisione tutto il resto, e curare
cache KV e posizionamento in memoria.

## Macchina e vincoli misurati

| Voce | Valore |
|---|---|
| Mac | MacBook Air M4, 16 GB RAM, 4 core performance + 6 efficiency |
| Limite memoria GPU (Metal) | 10.922 MiB (misurato da llama.cpp) |
| Motore | llama.cpp 0.9.0 (Homebrew) |
| Disco libero all'inizio | ~54 GB |

Il limite GPU è il vincolo principale: se modello + contesto lo superano, Metal va
in out-of-memory. Si può alzare solo con un comando `sudo`, che non ho usato.

## Modello di partenza

`Huihui-Qwen3.6-35B-A3B-abliterated-Q8_0.gguf` (37,8 GB, checksum verificato).

Struttura (misurata sul file):

| Parte | Peso a Q8 | Quota |
|---|---|---|
| Esperti (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`), 41 blocchi × 256 esperti | 32,7 GiB | 92,8% |
| Embedding + matrice di output | 1,0 GiB | 2,9% |
| Attention / DeltaNet (`attn_*`, `ssm_*`) | 1,3 GiB | 3,6% |
| Esperti condivisi, router, normalizzazioni | 0,2 GiB | 0,6% |

- 8 esperti attivi su 256 per token: per ogni token si usa circa il 3% dei pesi degli esperti.
- 30 blocchi DeltaNet (stato ricorrente) e 11 blocchi con attention classica: la cache KV è piccola.
- Il blocco 40 è la testa MTP (previsione multi-token); llama.cpp la ignora nell'uso normale.

Conseguenza: per stare interamente in GPU gli esperti devono scendere a circa 2 bit per peso.
È lo stesso regime della ricetta ds4 (esperti gate/up a IQ2_XXS, down a Q2_K, resto a Q8).

## Metodo di misura

- **Qualità:** divergenza KL rispetto ai logit del Q8 (`llama-perplexity --kl-divergence`),
  su 24 blocchi da 512 token di testo mai usato per la calibrazione
  (Wikipedia in inglese e italiano, codice Python). Più bassa è meglio; riporto anche
  la percentuale di token in cui la prima scelta coincide con quella del Q8.
- **Velocità:** `llama-bench`, 512 token di prompt e 96 generati, in token/s.
- **Calibrazione (imatrix):** calcolata sul Q8 con un testo separato (~48k token).
- Script: `quant.sh` (crea una variante), `evalq.sh` (la misura), risultati grezzi in `results/`.

## Precedente: Qwen3.8-27B denso (prima sessione)

| Variante | Esito |
|---|---|
| IQ3_XS (12,2 GB), tutto in GPU | Out-of-memory |
| IQ3_XS, 52 o 44 layer in GPU | Si carica, ma < 0,3 token/s |
| IQ2_M (10,3 GB), tutto in GPU, contesto 16k, KV q8 | Funziona, ~4,9 token/s |
| IQ2_M, contesto 24k | Out-of-memory |

## Fase 0 — Preparazione (riferimento e calibrazione)

| Passo | Esito |
|---|---|
| Logit di riferimento Q8 (24 blocchi × 512 token) | Fatto, 3,0 GB, perplessità Q8 = 2,40 |
| Matrice di importanza dal Q8 (93 blocchi, ~48k token) | Fatto, 29 minuti |

### Cosa ho imparato facendo girare il Q8 (37,8 GB) su 16 GB

Il Q8 non entra in RAM, quindi va letto dal disco a ogni passata. Tre problemi, tre correzioni:

| Problema | Effetto | Correzione | Tempo per passata (4 blocchi) |
|---|---|---|---|
| Micro-batch da 512 token | Ogni blocco rileggeva tutto il file | `-ub 2048`: una passata copre 4 blocchi | 600 s → 217 s |
| "Repack" dei pesi su CPU | llama.cpp copiava i 37 GB in memoria anonima: 30 GB di swap | `--no-repack`: i pesi restano mappati dal file | 217–290 s → vedi sotto |
| Page fault a 16 KB | Lettura a ~150 MB/s su un disco che ne fa 2.300 | Lettore in anticipo sincronizzato (`prefetch2.py`) | → **64 s** |

Il lettore in anticipo è una versione minima dello "SSD streaming" di ds4: legge il file
qualche GB davanti al calcolo, e capisce dov'è arrivato il calcolo lasciando piccoli buchi
non letti e controllando (con il tempo di una lettura senza cache) quando vengono toccati.

**Lezione per l'uso finale:** su CPU i formati Q8_0/Q4 vanno usati con `--no-repack`,
altrimenti il modello viene duplicato in RAM.

Matrice di importanza completata: 93 blocchi, 29 minuti in totale. Un solo esperto
(nel blocco 25) non è mai stato attivato dal testo di calibrazione.

## Fase 1 — Ricetta ds4 (variante A)

Esperti gate/up a IQ2_XXS (2,06 bit), esperti down a Q2_K (2,63 bit), tutto il resto a Q8.
File: 11,0 GiB utili (più la testa MTP, non caricata).

Incidente: la quantizzazione si è fermata all'ultimo blocco (il 40, testa MTP, senza dati di
calibrazione) lasciando il file senza intestazione. Recuperato con `recover.py`, che
ricostruisce l'intestazione dal log; i 40 blocchi utili erano già scritti.

### Qualità

| Variante | KL media | KL mediana | Prima scelta uguale al Q8 | Perplessità (Q8 = 2,40) |
|---|---|---|---|---|
| A — ds4 | 0,324 | 0,038 | 84,7% | 3,10 (+29%) |

### Velocità della variante A secondo dove stanno i pesi

| Configurazione | Prompt (token/s) | Generazione (token/s) |
|---|---|---|
| Tutto in GPU | Out-of-memory | — |
| GPU, esperti di 6 layer su CPU | 105 | 12,2 |
| GPU, esperti di 20 layer su CPU | 104 | 11,0 |
| GPU, tutti gli esperti su CPU | 125 | 7,7 |
| Solo CPU, 4 thread | 38 | 12,2 |
| Solo CPU, 8 thread | 37 | 10,1 |

Osservazioni:

- **In generazione la CPU da sola va quanto la GPU** (12,2 token/s). La GPU serve solo per
  leggere il prompt più in fretta (105 contro 38 token/s).
- Quindi il limite di 10,9 GB della GPU non è più il vincolo unico: su CPU il modello è
  mappato dal disco e il sistema può tenere in RAM solo gli esperti usati.
- 4 thread meglio di 8: i core efficiency rallentano.
- Sospetto: IQ2_XXS è un formato lento da decodificare. Da verificare con Q2_K.

## Fase 2 — Quale tensore degli esperti merita più bit?

Ho quantizzato una seconda variante (B) e poi assemblato le combinazioni con `mix.py`,
che prende ogni tensore da un file diverso senza riquantizzare.

| Variante | gate/up | down | resto | MiB esperti per layer | KL media | Prima scelta uguale |
|---|---|---|---|---|---|---|
| M2 | IQ2_XXS | IQ2_XXS | Q8 | 198 | 0,365 | 83,5% |
| A (ds4) | IQ2_XXS | Q2_K | Q8 | 216 | 0,324 | 84,7% |
| M3 | Q2_K | IQ2_XXS | Q8 | 234 | 0,275 | 86,1% |
| B | Q2_K | IQ2_XXS | **Q6** | 234 | 0,277 | 86,2% |
| M1 | Q2_K | Q2_K | Q8 | 252 | 0,244 | 87,3% |

Conclusioni:

- **Nessuna asimmetria forte tra gate, up e down.** Dare più bit a gate+up rende −0,045 di KL
  ogni 18 MiB per layer; darli a down rende −0,03/−0,04. La scelta di ds4 (più bit a down)
  qui non è la migliore: a parità di spesa conviene leggermente gate/up.
- **La parte non-esperti a Q6 invece che Q8 costa solo +0,002 di KL** e libera 0,57 GiB.
  Tenerla a Q8, come fa ds4, su questa macchina è uno spreco.
- La qualità segue quasi linearmente i bit spesi sugli esperti: circa −0,022 di KL ogni
  10 MiB per layer in più.

### Dove va il tempo in generazione (profilo CPU, variante B)

| Parte | Quota del tempo di calcolo |
|---|---|
| Non-esperti (attention, DeltaNet, matrice di output) | ~46% |
| Esperti gate+up (Q2_K) | ~30% |
| Esperti down (IQ2_XXS) | ~23% |

A parità di tensore IQ2_XXS costa circa 1,5 volte Q2_K in decodifica. Circa un terzo del
tempo i thread restano in attesa: le operazioni sono piccole e si parallelizzano male.

### Quanto è concentrato l'uso degli esperti

Dai conteggi di attivazione sul testo di calibrazione (48k token, argomenti molto vari):
in media il 60% degli esperti copre il 90% delle attivazioni, il 71% ne copre il 95%.
Su un testo vario quindi quasi tutti gli esperti servono: un modello molto più grande della
RAM andrebbe spesso a leggere dal disco. In una singola conversazione l'uso è probabilmente
più concentrato (da misurare).

## Fase 3 — Formato IQ2_S e scoperta sulla velocità

Variante C: tutti gli esperti a IQ2_S (2,56 bit), resto a Q5.

| Variante | Esperti | Resto | MiB esperti per layer | KL media | Prima scelta uguale |
|---|---|---|---|---|---|
| M1 | Q2_K | Q8 | 252 | 0,244 | 87,3% |
| C | IQ2_S | Q5 | 246 | 0,233 | 87,5% |

IQ2_S è leggermente meglio di Q2_K pur essendo più piccolo, e portare il resto a Q5 non fa danni visibili.

### La scoperta che cambia il progetto: tutto in GPU va più del doppio

| Configurazione | Prompt (token/s) | Generazione (token/s) |
|---|---|---|
| **Tutto in GPU, nessun esperto su CPU** (M2b, esperti IQ2_XXS) | **235** | **25,5** |
| GPU, esperti di 4 layer su CPU | 221 | 20,9 |
| GPU, esperti di 6–12 layer su CPU | 105–110 | 11–12 |
| Solo CPU, 4 thread | 33–39 | 10–12 |

Ogni layer i cui esperti restano su CPU costa un passaggio di dati GPU↔CPU a ogni token.
Appena il modello entra **interamente** nel limite GPU la generazione raddoppia e la lettura
del prompt va 6 volte più veloce della CPU. Quindi l'obiettivo diventa: la migliore qualità
possibile **dentro** il limite di 10,9 GB della GPU, senza nessun layer su CPU.

### Decodifica speculativa MTP: non aiuta

| Configurazione | Generazione (token/s) | Bozze accettate |
|---|---|---|
| Tutto in GPU, senza MTP | 22,3 / 21,1 | — |
| Tutto in GPU, con MTP | 20,8 / 21,1 | 58–67% |
| Tutto in GPU, MTP con 3 token di bozza | 17,9 / 17,0 | 58–67% |

Il modello accetta circa due bozze su tre, ma verificare due token insieme costa quasi il
doppio, quindi il guadagno si annulla. MTP scartata; la testa MTP (blocco 40) non serve.

## Fase 4 — Il tetto reale della memoria GPU

Il limite dichiarato è 10.922 MiB, ma quello reale è più basso perché anche le altre app
(gestore finestre, app Claude, browser) usano memoria GPU.

| Prova (pesi su GPU + buffer di calcolo e stato) | Totale | Esito |
|---|---|---|
| 9.557 MiB di pesi + 578 | 10.135 MiB | OK |
| 9.803 MiB di pesi + 578 | 10.381 MiB | Out-of-memory |
| 10.049 MiB di pesi + 578 | 10.627 MiB | Out-of-memory |

Tetto reale: circa **10.250 MiB** in totale. In chat i buffer pesano meno (contesto 16k:
320 MiB di cache KV a 16 bit, 63 di stato ricorrente, 64–124 di calcolo), quindi restano
circa **9.600 MiB per i pesi**.

Conti per layer, con la parte non-esperti a Q5 (1.490 MiB su GPU): agli esperti restano
~8.100 MiB, cioè **~203 MiB per layer** (IQ2_XXS uniforme ne usa 198; IQ2_S 246).

Due incidenti di percorso: disco pieno durante una serie di varianti (risolto eliminando
le varianti A e B, ormai ridondanti) e una serie intera fallita per out-of-memory perché
avevo stimato il tetto a 10,9 GB.

### Conseguenza: due profili

| Profilo | Requisito | Esperti |
|---|---|---|
| Veloce | Nessuno, tutto in GPU | ~IQ2_XXS con ritocchi per layer |
| Qualità | Qualche layer di esperti su CPU, oppure limite GPU alzato a mano | IQ2_S |

## Fase 5 — Sensibilità per layer e per tensore

Partendo da tutti gli esperti a IQ2_XXS (KL 0,374 con il resto a Q5), ho portato a IQ2_S un
gruppo alla volta.

| Cosa passa a IQ2_S | MiB in più | KL media | Guadagno | Guadagno per 384 MiB |
|---|---|---|---|---|
| Layer 0–7 | 384 | 0,355 | −0,018 | −0,018 |
| Layer 8–15 | 384 | 0,341 | −0,033 | −0,033 |
| Layer 16–23 | 384 | 0,342 | −0,032 | −0,032 |
| Layer 24–31 | 384 | 0,350 | −0,024 | −0,024 |
| Layer 32–39 | 384 | 0,349 | −0,025 | −0,025 |
| Solo gate (tutti i layer) | 640 | 0,331 | −0,042 | −0,025 |
| Solo up (tutti i layer) | 640 | 0,331 | −0,043 | −0,026 |
| Solo down (tutti i layer) | 640 | 0,325 | −0,049 | −0,029 |

Conclusioni:

- La sensibilità è **quasi piatta**. I layer centrali (8–23) rendono un po' di più, i primi 8
  un po' di meno; gate, up e down si equivalgono.
- I guadagni si sommano: i cinque gruppi insieme danno −0,132, il modello intero a IQ2_S −0,141.
- Quindi giocare sull'allocazione per layer, da solo, rende poco: con i ~200–400 MiB liberi si
  arriverebbe a KL ~0,34.

## Fase 6 — Potatura degli esperti rari

Idea: l'uso degli esperti è sbilanciato, quindi invece di abbassare i bit a tutti si possono
**eliminare gli esperti meno usati** e spendere la memoria liberata in precisione per gli altri.

Quota di attivazioni persa eliminando gli N esperti meno usati per layer (dai conteggi di calibrazione):

| Esperti eliminati per layer | Memoria esperti risparmiata | Attivazioni perse (media) | Layer peggiore |
|---|---|---|---|
| 16 | 6% | 0,4% | 2,5% |
| 32 | 12,5% | 1,2% | 5,6% |
| 48 | 19% | 2,4% | 9,1% |
| 64 | 25% | 4,1% | 13,0% |
| 96 | 37,5% | 9,1% | 22,4% |

Quando un esperto eliminato sarebbe stato scelto, il router prende il successivo in classifica.
Strumento: `prune.py` (toglie gli esperti dai tensori e dal router, aggiorna i metadati,
elimina la testa MTP).

Primo test, stessa memoria GPU (~9.400 MiB di pesi), stesso testo di valutazione:

| Variante | Esperti per layer | Formato | KL media | Prima scelta uguale |
|---|---|---|---|---|
| M2b | 256 | IQ2_XXS | 0,374 | 83,1% |
| **P48** | **208** | **IQ2_S** | **0,295** | **85,2%** |
| C (non entra in GPU) | 256 | IQ2_S | 0,233 | 87,5% |

La potatura costa +0,063 di KL ma permette un formato che ne recupera 0,141: saldo −0,078.

**Cautela:** i conteggi vengono da Wikipedia e codice. Esperti rari su quel testo potrebbero
essere importanti in chat (ragionamento, formato dei turni). Prima di adottarla va verificata
su testo in formato chat.

### Verifica su testo in formato chat: la potatura non regge

Ho generato 60 conversazioni (italiano e inglese; codice, ragionamento, scrittura; metà con
"thinking"), 15,6k token per calibrare e 7,5k per valutare, e ho ricalcolato sul Q8 conteggi
degli esperti e logit di riferimento.

Gli esperti rari su Wikipedia **non** sono rari in chat: i due insiemi dei 48 meno usati
coincidono solo al 46%.

| Criterio di potatura (48 esperti per layer) | Attivazioni perse su Wikipedia | Attivazioni perse in chat |
|---|---|---|
| Conteggi Wikipedia/codice | 2,4% | **13,0%** |
| Conteggi combinati | 3,8% | 3,9% |

Qualità sul testo in formato chat:

| Variante | KL media (chat) | Prima scelta uguale (chat) |
|---|---|---|
| M2b — 256 esperti, IQ2_XXS | 0,136 | 89,1% |
| P48 — 208 esperti (potati su Wikipedia), IQ2_S | **0,289** | 84,8% |
| C — 256 esperti, IQ2_S | 0,076 | 91,9% |

**Conclusione: potatura scartata.** Fuori dal dominio di calibrazione fa più danni della
quantizzazione più aggressiva (0,289 contro 0,136). Gli esperti "rari" sono specializzati, non
inutili: su un argomento mai visto in calibrazione (un'altra lingua, matematica, ecc.) il
danno sarebbe dello stesso ordine. Anche potando con conteggi combinati il conto in chat non
torna: il danno stimato della potatura supera il guadagno del formato migliore.

Lezione generale: la KL va misurata sul tipo di testo che si userà davvero. Sul testo chat
tutte le varianti sono molto più vicine al Q8 che su Wikipedia.

## Fase 7 — Velocità al variare dei layer su CPU

| Variante | Layer con esperti su CPU | Prompt (token/s) | Generazione (token/s) |
|---|---|---|---|
| M2b (IQ2_XXS) | 0 | 235 | 25,5 |
| M2b | 4 | 221 | 20,9 |
| M2b | 8 | 161 | 15,2 |
| M2b | 16 | 160 | 12,2 |
| C (IQ2_S) | 7 (minimo per non andare in out-of-memory) | 95 | 13,1 |
| C | 10 | 106 | 11,5 |
| C | 14 | 76 | 9,8 |

Ogni layer lasciato su CPU costa circa 1,2 token/s all'inizio.

## Fase 8 — Calibrazione unita (Wikipedia + codice + chat)

Matrice di importanza unita (93 + 30 blocchi, `merge_imatrix.py`) e riquantizzazione di tutti
gli esperti a IQ2_XXS.

| Variante | Calibrazione | KL Wikipedia/codice | KL chat |
|---|---|---|---|
| M2b | Solo Wikipedia/codice | 0,374 | 0,136 |
| D | Unita | 0,367 | 0,131 |

Guadagno piccolo (2–4%) ma su entrambi i testi.

## Fase 9 — Assemblaggio finale e prove d'uso

**Profilo veloce (F7):** base D (IQ2_XXS, calibrazione unita) con gli esperti dei layer 9–15
presi da C (IQ2_S), testa MTP rimossa. 9.674 MiB di pesi su GPU.

| Variante | KL Wikipedia/codice | KL chat | Prima scelta uguale (chat) |
|---|---|---|---|
| D — tutto IQ2_XXS | 0,367 | 0,131 | 88,9% |
| **F7 — layer 9–15 a IQ2_S** | **0,337** | **0,122** | **89,6%** |

Prove in configurazione reale (contesto con cache KV a 8 bit, micro-batch 256):

| Prova | Esito |
|---|---|
| Contesto 16k, prompt da 10,8k token | OK: 163 token/s in lettura, 17,6 in generazione, riassunto corretto in italiano |
| Contesto 32k, prompt da 22,5k token | OK: 128 token/s in lettura, 14,0 in generazione |
| Chat, profilo veloce, domanda breve | OK: 26,3 token/s |
| Chat, profilo qualita, funzione Python senza thinking | OK: 21,1 token/s; codice giusto nell'idea ma con un refuso e un output inventato |

Il margine di memoria GPU del profilo veloce è di circa 150–250 MiB a 16k di contesto: con
molte app grafiche aperte può andare in out-of-memory. In quel caso basta chiudere app o
aggiungere `-ncmoe 2` al comando.

**Profilo qualita:** variante C senza testa MTP. Per stare nel limite tiene su CPU gli esperti
di 7 layer. Se il limite GPU viene alzato a mano (`sudo sysctl iogpu.wired_limit_mb=13000`,
si azzera al riavvio) lo script la carica tutta in GPU: **questa strada non è stata provata**,
perché richiede un comando di sistema che non ho eseguito; lascerebbe circa 3,5 GB al resto.

## Idee non provate

- Limite GPU alzato: profilo qualita tutto in GPU, atteso ~25 token/s.
- Un modello più piccolo a più bit contro questo 35B a ~2 bit: su 16 GB potrebbe essere più
  affidabile.
- Riquantizzare anche il profilo qualita con la calibrazione unita (atteso −2/4% di KL).
- Formati intermedi (IQ2_XS) per usare meglio gli ultimi ~150 MiB.

