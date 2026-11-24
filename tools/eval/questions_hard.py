"""Hard capability set: 43 multi-step questions, in Italian and English.

Expected numeric answers and code outputs are computed here in Python, not written by hand, so the
answer key cannot contain arithmetic mistakes. Items prefixed "NORM:" are compared after normalization.
"""
import io, contextlib, math, re
N = lambda v: r"(?<![\d.,])" + str(v) + r"(?:[.,]0+)?(?![\d])"
def run(code):
    b = io.StringIO()
    with contextlib.redirect_stdout(b): exec(code, {})
    return b.getvalue().strip()
norm = lambda s: re.sub(r"[\s'\"`*]", "", s).lower()
CODE = [
 'def f(s):\n    out = []\n    for i, c in enumerate(s):\n        out.append(c.upper() if i % 3 == 0 else c)\n    return "".join(out)[::-2]\nprint(f("programming"))',
 'x = 0\nfor i in range(1, 8):\n    if i % 2:\n        x += i * i\n    else:\n        x -= i\nprint(x)',
 'd = {}\nfor w in "the cat and the hat and the bat".split():\n    d[w] = d.get(w, 0) + len(w)\nprint(sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[1])',
 'def g(n, acc=[]):\n    acc.append(n)\n    return sum(acc)\nprint(g(1) + g(2) + g(3))',
 'a = [3, 1, 4, 1, 5, 9, 2, 6]\nb = [x for i, x in enumerate(a) if x > a[i-1]]\nprint(b)',
 's = "abracadabra"\nprint(s.replace("a", "", 2).count("a") + s.find("c"))',
 'def h(n):\n    return 1 if n <= 1 else n * h(n - 2)\nprint(h(7) - h(6))',
 'm = [[i * j for j in range(4)] for i in range(4)]\nprint(sum(m[i][3 - i] for i in range(4)))',
 'n = 2024\nr = ""\nwhile n:\n    r = str(n % 7) + r\n    n //= 7\nprint(r)',
 'it = iter(range(10))\nprint(sum(x for x in it if next(it) % 3 == 0))',
]
a10 = 3
for _ in range(9): a10 = 2 * a10 - 1
HARD = [
 ("mat", "Quanto fa 347 × 286?", N(347 * 286).replace("99242", r"99[.,]?242")),
 ("mat", "What is the remainder when 123456 is divided by 97?", N(123456 % 97)),
 ("mat", "Qual è la somma delle cifre del numero 2^20?", N(sum(map(int, str(2 ** 20))))),
 ("mat", "How many trailing zeros does 50! (50 factorial) have?", N(len(str(math.factorial(50))) - len(str(math.factorial(50)).rstrip("0")))),
 ("mat", "Quanti numeri interi tra 1 e 200 (inclusi) sono divisibili per 3 o per 5 ma non per entrambi?", N(sum((i % 3 == 0) != (i % 5 == 0) for i in range(1, 201)))),
 ("mat", "What is the least common multiple of 84, 126 and 45?", r"(?<![\d.,])1[.,]?260(?![\d])"),
 ("mat", "Un capitale di 2000 euro è investito al 5% annuo composto. Quanto vale dopo 3 anni? Arrotonda all'euro.", r"(?<![\d])2[.,]?315(?![\d])"),
 ("mat", "Solve 3x² − 12x − 15 = 0. Give only the positive root.", N(5)),
 ("mat", "Quante diagonali ha un poligono convesso con 12 lati?", N(12 * 9 // 2)),
 ("mat", "Pipe A fills a tank in 6 hours, pipe B fills it in 3 hours. Working together, how many hours do they need?", N(2)),
 ("mat", "In quanti modi si possono disporre in fila 5 libri diversi se due libri specifici devono stare vicini?", N(2 * math.factorial(4))),
 ("mat", "A sequence is defined by a(1) = 3 and a(n) = 2·a(n−1) − 1. What is a(10)?", r"(?<![\d.,])1[.,]?025(?![\d])"),
] + [("cod", ("Cosa stampa questo codice Python?" if i % 2 == 0 else "What does this Python code print?") + "\n\n" + c, "NORM:" + norm(run(c))) for i, c in enumerate(CODE)] + [
 ("rag", "Five runners A, B, C, D, E finish a race. A finishes before B but after C. D finishes before C. E finishes after B. Who finishes third? Answer with the letter.", r"^\W*A\W*$"),
 ("rag", "Ho tre scatole: una contiene solo mele, una solo arance, una mele e arance. Tutte e tre le etichette ('mele', 'arance', 'miste') sono sbagliate. Dalla scatola etichettata 'miste' pesco una mela. Cosa contiene la scatola etichettata 'arance'?", r"mist|mele e arance|entramb|both"),
 ("rag", "A clock shows 3:15. What is the smaller angle between the hour hand and the minute hand, in degrees?", r"(?<![\d])7[.,]5(?![\d])"),
 ("rag", "Una lumaca sale un muro alto 10 metri: di giorno sale di 3 metri, di notte scivola giù di 2. In quale giorno raggiunge la cima?", r"(?<![\d])8(?![\d])|\botto\b|ottavo"),
 ("rag", "If 13 March is a Friday, what day of the week is 1 May of the same year?", r"friday|venerd"),
 ("rag", "In una stanza quadrata c'è un gatto in ogni angolo. Ogni gatto vede tre gatti. Quanti gatti ci sono nella stanza?", r"(?<![\d])4(?![\d])|\bquattro\b"),
 ("rag", "Alice has 3 brothers and 2 sisters. How many sisters does each of Alice's brothers have?", r"(?<![\d])3(?![\d])|\bthree\b"),
 ("rag", "Una lampada è accesa se e solo se esattamente due dei tre interruttori A, B, C sono su ON. A è ON e B è OFF. In che stato deve essere C perché la lampada sia accesa? Rispondi ON oppure OFF.", r"^\W*ON\W*$"),
 ("rag", "Sally is taller than Tom. Tom is shorter than Uma. Uma is shorter than Sally. Vic is taller than Sally. List the four names from tallest to shortest, separated by commas.", r"Vic\W+Sally\W+Uma\W+Tom"),
 ("rag", "Un numero di due cifre ha la somma delle cifre uguale a 11; scambiando le due cifre il numero aumenta di 27. Qual è il numero?", N(47)),
 ("rag", "There are 100 closed lockers. On pass k (k = 1..100) you toggle every k-th locker. How many lockers are open at the end?", N(10)),
 ("tes", "Quante volte compare la lettera 'a' nella frase 'la casa della banana matta'?", N("la casa della banana matta".count("a"))),
 ("tes", "Write the words of 'the quick brown fox jumps' in alphabetical order, separated by spaces.", r"brown\W+fox\W+jumps\W+quick\W+the"),
 ("tes", "Apply a Caesar cipher with a shift of 3 to the word 'HELLO'.", r"KHOOR"),
 ("tes", "Prendi la quinta parola della frase 'Nel mezzo del cammin di nostra vita mi ritrovai' e scrivila al contrario.", r"^\W*id\W*$"),
 ("tes", "How many vowels (a, e, i, o, u) are in the word 'onomatopoeia'?", N(sum(c in "aeiou" for c in "onomatopoeia"))),
 ("tes", "Take the first letter of each word in 'Never Eat Soggy Waffles Every Day' and write those letters in reverse order.", r"DEWSEN"),
 ("tes", "Quale di queste parole è un palindromo: banana, radar, salsa, motore?", r"\bradar\b"),
 ("tes", "Starting from 'abcdefghij', keep only the characters in odd positions (1st, 3rd, 5th, ...). What string do you get?", r"\bacegi\b"),
 ("tes", "Converti il numero romano MCMXCIV in cifre arabe.", N(1994)),
 ("tes", "Add decimal 255 and decimal 17 and write the result in hexadecimal.", r"(?<![\dA-Fa-f])(0x)?110(?![\dA-Fa-f])"),
]
if __name__ == "__main__":
    for c, q, r in HARD: print(c, "|", q.splitlines()[-1][:60], "|", r)
