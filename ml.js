// VARDAN offline dimaag (ml.js): UI ke buildLocalResponse se jud'ta hai
// VARDAN ka dimaag: data -> saaf text -> numbers -> neural network
const DATA = {
  namaste: "namaste,namaskar,hello,hi,hey,hii vardan,hello ji,good morning,ram ram,नमस्ते,हेलो वरदान",
  samay: "time kya hua hai,time batao,samay batao,kitne baje hain,kitna baja hai,abhi kitna time hai,what is the time,current time,baje kitne,समय क्या हुआ है,कितने बजे हैं",
  tareekh: "aaj ki date kya hai,date batao,tareekh batao,aaj kaunsi tareekh hai,aaj kya din hai,aaj konsa din hai,today date,what is the date today,आज की तारीख क्या है,आज कौन सा दिन है",
  yaad: "yaad rakhna ki kal test hai,yaad rakho mujhe doodh lana hai,ye note kar lo,note karo meri meeting hai,isko yaad rakhna,yaad rakh lena,ye likh lo,mat bhulna,remember this,यह याद रखना,नोट कर लो",
  dhanyavad: "thank you,thanks,thank you so much,thanks vardan,dhanyavad,shukriya,bahut shukriya,bahut accha kiya,धन्यवाद,शुक्रिया",
  alvida: "bye,bye bye,ok bye,alvida,tata,good night,phir milenge,chalta hu,ab band karo,see you later,अलविदा,फिर मिलेंगे",
  anya: "khana kaise banate hain,chai kaise banti hai,cricket ka score batao,python kya hai,ye kya hota hai,mujhe ek kahani sunao,gana chalao,joke sunao,bharat ki rajdhani kya hai,shahar kahan hai,mausam kaisa hai,mausam batao,how to make tea,tum kya kar sakte ho,मुझे कहानी सुनाओ"
};
const LABELS = Object.keys(DATA);

// Chhote aur alag-alag spelling ko ek jaisa banana
const SPELLING = { tym: "time", aj: "aaj", h: "hai", he: "hai", plz: "please", thnx: "thanks", thanx: "thanks", thanku: "thank you", thankyou: "thank you", gud: "good", nyt: "night", krlo: "kar lo", karlo: "kar lo", krna: "karna", yad: "yaad", tarikh: "tareekh", konsa: "kaunsa", konsi: "kaunsi" };

function clean(text) {
  return text.toLowerCase().replace(/[?!.,।]/g, " ").trim().split(/\s+/)
    .map(w => w.replace(/(.)\1{2,}/g, "$1"))   // helloooo -> hello jaisa
    .map(w => SPELLING[w] || w)
    .join(" ").replace(/([a-z])\1+/g, "$1");   // hello -> helo, aaj -> aj
}

// Shabd aur unke chhote tukde
function pieces(text) {
  return clean(text).split(" ").flatMap(w => {
    const p = " " + w + " ", out = ["w:" + w];
    for (let n = 2; n <= 3; n++)
      for (let i = 0; i + n <= p.length; i++) out.push(p.slice(i, i + n));
    return out;
  });
}

// Ek hidden layer wala neural network (deep learning ka pehla kadam)
function train(taught = []) {
  const data = LABELS.flatMap(l => DATA[l].split(",").map(t => [t, l])).concat(taught);
  const vocab = new Map();
  data.forEach(([t]) => pieces(t).forEach(p => vocab.has(p) || vocab.set(p, vocab.size)));

  // Vakya ko sirf maujood tukdon ki list banate hain, isliye training tez hai
  const vector = text => {
    const count = new Map();
    pieces(text).forEach(p => vocab.has(p) && count.set(vocab.get(p), (count.get(vocab.get(p)) || 0) + 1));
    const size = Math.hypot(...count.values()) || 1;
    return [...count].map(([i, c]) => [i, c / size]);
  };

  let seed = 7;
  const rand = () => ((seed = seed * 16807 % 2147483647) / 2147483647 - 0.5) * 0.5;
  const H = 16, RATE = 0.2;
  const A = Array.from({ length: H }, () => Array.from({ length: vocab.size }, rand));
  const B = LABELS.map(() => Array.from({ length: H }, rand));
  const a = Array(H).fill(0), b = LABELS.map(() => 0);

  const forward = x => {
    const h = A.map((w, n) => Math.tanh(x.reduce((s, [i, v]) => s + w[i] * v, a[n])));
    const z = B.map((w, c) => w.reduce((s, v, n) => s + v * h[n], b[c]));
    const e = z.map(v => Math.exp(v - Math.max(...z))), total = e.reduce((s, v) => s + v);
    return { h, p: e.map(v => v / total) };
  };

  const samples = data.map(([t, l]) => [vector(t), LABELS.indexOf(l)]);
  for (let round = 0; round < 150; round++)
    for (const [x, y] of samples) {
      const { h, p } = forward(x);
      const error = p.map((v, c) => v - (c === y ? 1 : 0));
      const back = h.map((v, n) => (1 - v * v) * error.reduce((s, e, c) => s + e * B[c][n], 0));
      error.forEach((e, c) => { h.forEach((v, n) => B[c][n] -= RATE * e * v); b[c] -= RATE * e; });
      back.forEach((d, n) => { x.forEach(([i, v]) => A[n][i] -= RATE * d * v); a[n] -= RATE * d; });
    }

  return {
    examples: data.length,
    guess(text) {
      const { p } = forward(vector(text));
      const score = Math.max(...p);
      const parts = pieces(text);   // anjaane akshar ho to pakka mat maano
      const known = parts.filter(x => vocab.has(x)).length / parts.length >= 0.6;
      return { label: LABELS[p.indexOf(score)], score, sure: known && score >= 0.6 };
    }
  };
}

const VardanML = (() => {
  const NOTES_KEY = "vardan_notes";
  const model = train([]);
  const loadNotes = () => { try { return JSON.parse(localStorage.getItem(NOTES_KEY) || "[]"); } catch (e) { return []; } };
  const saveNotes = (list) => { try { localStorage.setItem(NOTES_KEY, JSON.stringify(list)); } catch (e) {} };
  const pick = (lang, hi, en) => (lang === "hi" ? hi : en);

  function math(t) {
    const m = t.match(/^(-?\d+(?:\.\d+)?)\s*(\+|-|\*|x|×|\/|÷|plus|minus|guna|bhaag)\s*(-?\d+(?:\.\d+)?)$/);
    if (!m) return null;
    const a = Number(m[1]), b = Number(m[3]), op = m[2];
    if (["/", "÷", "bhaag"].includes(op) && b === 0) return "Zero se bhaag nahin ho sakta।";
    const r = ["+", "plus"].includes(op) ? a + b : ["-", "minus"].includes(op) ? a - b : ["/", "÷", "bhaag"].includes(op) ? a / b : a * b;
    return "Jawab: " + Number(r.toFixed(6));
  }

  function reply(prompt, lang = "auto") {
    const t = String(prompt || "").toLowerCase().trim();
    if (!t) return null;

    if (/^(mere |my )?notes?( dikhao| batao)?$/.test(t)) {
      const notes = loadNotes();
      return notes.length ? notes.map((n, i) => (i + 1) + ". " + n).join("\n") : "Abhi koi note nahin hai।";
    }
    if (/^(sab )?notes? (mitao|delete karo|hatao)$/.test(t)) {
      saveNotes([]);
      return "Saare notes mita diye।";
    }
    const mathAns = math(t);
    if (mathAns) return mathAns;

    const res = model.guess(t);
    if (!res.sure) return null;   // pakka na ho to fallback (demo/backend) par chhodo

    const d = new Date();
    switch (res.label) {
      case "namaste":
        return pick(lang, "नमस्ते! मैं VARDAN हूँ। आप क्या जानना चाहेंगे?", "Namaste! Main VARDAN hoon. Kya poochna chahenge?");
      case "samay":
        return pick(lang, "अभी का समय है " + d.toLocaleTimeString("hi-IN", { hour: "2-digit", minute: "2-digit" }) + "।", "Abhi " + d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) + " ho rahe hain.");
      case "tareekh":
        return pick(lang, "आज की तारीख " + d.toLocaleDateString("hi-IN") + " है।", "Aaj ki tareekh " + d.toLocaleDateString() + " hai.");
      case "yaad": {
        const note = t.replace(/^(yaad rakho|yaad rakhna|remember|note karo|note)[:\s-]*/, "").trim();
        if (!note) return "Kya yaad rakhna hai? Jaise: yaad rakho kal test hai";
        const list = loadNotes();
        list.unshift(note);
        saveNotes(list.slice(0, 200));
        return pick(lang, "ठीक है, मैंने याद रख लिया: " + note, "Theek hai, yaad rakh liya: " + note);
      }
      case "dhanyavad":
        return pick(lang, "आपका स्वागत है!", "Aapka swagat hai!");
      case "alvida":
        return pick(lang, "फिर मिलते हैं। अपना ध्यान रखिए!", "Phir milte hain. Apna dhyan rakhiye!");
      default:
        return null;
    }
  }

  return { reply, guess: (t) => model.guess(t) };
})();

window.VardanML = VardanML;
