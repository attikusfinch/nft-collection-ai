function catalog() {
  const scenes = [
    ["Лежит", "lying", "лежит лёжа"],
    ["Сидит", "sitting", "сидит"],
    ["Стоит", "standing", "стоит"],
    ["На Луне", "on the Moon", "moon луна космос"],
    ["За обедом", "eating", "еда lunch ест"],
    null,
    ["Пират", "pirate", "капитан corsair captain пиратский"],
    ["Шеф-повар", "chef", "повар cook"],
    ["Диджей", "DJ", "наушники music"],
    ["В библиотеке", "in the library", "library книги"],
    ["В корзинке", "in a flower basket", "basket корзина"],
    ["Первый снег", "in the snow", "snow зима winter"],
    ["Король зари", "Crown of Dawn", "king crown король корона"],
    ["Звёздный маг", "Star Mage", "wizard magician волшебник маг"],
    ["Страж орбиты", "Orbit Keeper", "astronaut космонавт"],
    ["Подсолнухи", "Sunflowers", "sunflower лето"],
    ["Ковбой", "Cowboy", "вестерн western"],
    ["Ночь тыкв", "Pumpkin Night", "тыква хэллоуин halloween"],
    ["В очках", "Scholar", "glasses очки профессор"],
    ["Среди роз", "Rose Garden", "roses розы"],
    ["В коробке", "Cardboard Castle", "box коробка"],
  ];
  const coats = ["Белый", "Чёрный", "Рыжий"];
  const lights = ["Свет сцены", "Сияние", "Закат", "Сумерки"];
  const count = () => 16;
  const light = (n) => (n ^ (n >> 7) ^ (n >> 14)) & 3;
  function parse(input) {
    const words = (s) =>
      s
        .toLowerCase()
        .replaceAll("ё", "е")
        .replace(/[^а-яa-z0-9]+/g, " ")
        .trim()
        .split(/ +/)
        .filter(Boolean);
    const colors = [
      ["белый", "white"],
      ["черный", "black"],
      ["ginger", "orange", "рыжий"],
    ];
    const parts = words(input).filter(
      (x) =>
        ![
          "cat",
          "kitten",
          "кот",
          "котик",
          "котенок",
          "кошка",
          "a",
          "the",
          "on",
          "in",
          "в",
          "на",
        ].includes(x),
    );
    const found = colors
      .map((a, i) => (parts.some((p) => a.includes(p)) ? i : -1))
      .filter((i) => i >= 0);
    if (found.length > 1) return null;
    const terms = parts.filter((p) => !colors.flat().includes(p));
    const candidates = scenes
      .map((s, i) =>
        s && terms.length && terms.every((w) => words(s.join(" ")).includes(w))
          ? i
          : -1,
      )
      .filter((i) => i >= 0);
    if (candidates.length !== 1) return null;
    const scene = candidates[0],
      coat = found[0] ?? -1;
    return {
      scene,
      coat,
      request: coat === -1 ? 128 + scene : scene * 3 + coat,
    };
  }
  // Demo uses the same cycle rules. This state lives only as long as the page.
  function deck(random = Math.random, preview = null) {
    const rand = (n) => Math.floor(random() * n);
    const states = new Map();
    const state = (t) => {
      if (!states.has(t))
        states.set(t, {
          issued: 0,
          taken: 0,
          start: rand(32768),
          step: 2 * rand(16384) + 1,
        });
      return states.get(t);
    };
    // Count the opening portrait in the demo's first round, too.
    if (preview) {
      const { theme, seed } = preview,
        s = state(theme),
        slot = seed >> 15;
      s.start = (seed - 6337 * slot) & 32767;
      s.issued = 1;
      s.taken = 1 << slot;
    }
    return function next(scene, coat = -1) {
      const base = scene * 3;
      let t = base + coat;
      if (coat < 0) {
        const list = [base, base + 1, base + 2],
          min = Math.min(...list.map((k) => state(k).issued));
        const available = list.filter((k) => state(k).issued === min);
        t = available[rand(available.length)];
      }
      const s = state(t),
        n = count(t);
      if (s.issued >= n * 32768) return null;
      const free = Array.from({ length: n }, (_, i) => i).filter(
        (i) => !(s.taken & (1 << i)),
      );
      const slot = free[rand(free.length)];
      const coords =
        (s.start + Math.floor(s.issued / n) * s.step + 6337 * slot) & 32767;
      s.taken = free.length === 1 ? 0 : s.taken | (1 << slot);
      s.issued++;
      return { theme: t, seed: slot * 32768 + coords };
    };
  }
  return { scenes, coats, lights, parse, count, light, deck };
}
module.exports = catalog;
