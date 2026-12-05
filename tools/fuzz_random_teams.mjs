// Generate random Reg M-D-legal teams for fuzzing, validated by Showdown's own validator.
//
//   node tools/fuzz_random_teams.mjs <showdown_repo> <count> <seed> [format]
//
// Prints a JSON list of packed team strings. Each set: a random legal species (one per
// team), a random legal ability, up to four random learnable moves (half the time with
// Protect forced in), a distinct random legal item (Mega stones on their own species
// a third of the time), random nature and a random Stat Point spread (<=32/stat, <=66
// total). Every set and team is accepted by `TeamValidator` before it is printed, so a
// crash downstream is a bot bug, not an illegal input.
import { createRequire } from 'node:module';
import path from 'node:path';

const [, , repo, countArg, seedArg, formatArg] = process.argv;
const require = createRequire(import.meta.url);
const sim = require(path.join(path.resolve(repo), 'dist', 'sim'));
const { Dex, TeamValidator, Teams } = sim;
const format = formatArg || 'gen9championsvgc2026regmd';
const validator = TeamValidator.get(format);
const dex = Dex.forFormat(Dex.formats.get(format));

let state = Number(seedArg || 1) >>> 0 || 1;
function rand() {
  // xorshift32: deterministic per seed.
  state ^= state << 13; state >>>= 0;
  state ^= state >>> 17;
  state ^= state << 5; state >>>= 0;
  return state / 0x100000000;
}
const pick = (arr) => arr[Math.floor(rand() * arr.length)];
function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

const allSpecies = dex.species.all().filter((s) => !s.isNonstandard && !s.battleOnly && !s.isMega);
const allItems = dex.items.all().filter((i) => !i.isNonstandard);
const natures = dex.natures.all().map((n) => n.name);

function learnable(species) {
  const out = new Set();
  let cur = species;
  const seen = new Set();
  while (cur && !seen.has(cur.id)) {
    seen.add(cur.id);
    const ls = dex.species.getLearnsetData(cur.id);
    for (const id of Object.keys(ls?.learnset || {})) {
      const m = dex.moves.get(id);
      if (m.exists && !m.isNonstandard) out.add(m.name);
    }
    cur = cur.prevo ? dex.species.get(cur.prevo) : (cur.baseSpecies !== cur.name ? dex.species.get(cur.baseSpecies) : null);
  }
  return [...out];
}

function randomSpread() {
  const evs = { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
  let left = 66;
  for (const k of shuffle(Object.keys(evs))) {
    const v = Math.min(32, Math.floor(rand() * (Math.min(32, left) + 1)));
    evs[k] = v;
    left -= v;
  }
  return evs;
}

function randomSet(usedItems) {
  for (let attempt = 0; attempt < 60; attempt++) {
    const species = pick(allSpecies);
    const abilities = Object.entries(species.abilities)
      .filter(([slot, ab]) => slot !== 'S' && Boolean(ab))
      .map(([, ab]) => ab);
    const moves = learnable(species);
    if (!moves.length) continue;
    const chosen = shuffle(moves).slice(0, 4);
    if (rand() < 0.5 && moves.includes('Protect') && !chosen.includes('Protect')) chosen[0] = 'Protect';
    let item = '';
    const stones = allItems.filter((i) => i.megaStone && (i.itemUser || []).includes(species.name));
    if (stones.length && rand() < 0.34) item = pick(stones).name;
    else {
      const pool = allItems.filter((i) => !usedItems.has(i.name) && !i.megaStone);
      if (pool.length) item = pick(pool).name;
    }
    if (usedItems.has(item)) continue;
    const set = {
      name: '', species: species.name, item, ability: pick(abilities), moves: [...new Set(chosen)],
      nature: pick(natures), evs: randomSpread(), ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      level: 50, gender: '',
    };
    const problems = validator.validateSet(set, {});
    if (!problems) return set;
  }
  return null;
}

const count = Number(countArg || 10);
const teams = [];
let guard = 0;
while (teams.length < count && guard++ < count * 50) {
  const used = new Set();
  const species = new Set();
  const team = [];
  while (team.length < 6) {
    const set = randomSet(used);
    if (!set) break;
    const base = dex.species.get(set.species).baseSpecies;
    if (species.has(base)) continue;
    species.add(base);
    used.add(set.item);
    team.push(set);
  }
  if (team.length < 6) continue;
  const problems = validator.validateTeam(team);
  if (problems) continue;
  teams.push(Teams.pack(team));
}
process.stdout.write(JSON.stringify(teams));
