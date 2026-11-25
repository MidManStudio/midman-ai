// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/files.js"
// ============================================================================
// Works out which files a person gave the page: the two files of a run, or the zip of a Train
// run's artifact. Works on anything with a `name` and an `arrayBuffer()` (a File, or a fake in
// a test).
import { findInZip } from "./zip.js";

export class FilesError extends Error {
  constructor(message) {
    super(message);
    this.name = "FilesError";
  }
}

const WEIGHTS = ["weights.safetensors", "state.safetensors"];
const TOKENIZER = "tokenizer.txt";

function decodeText(bytes, name) {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw new FilesError(`${name} is not UTF-8 text`);
  }
}

async function bytesOf(file) {
  return new Uint8Array(await file.arrayBuffer());
}

/**
 * From the files given, the model's weights (`Uint8Array`) and tokenizer (text), with the
 * names they came from: `{ weights, tokenizer, weightsName, tokenizerName }`.
 *
 * Accepted: a `weights.safetensors` (or `state.safetensors`) with a `tokenizer.txt`, given
 * together; or a `.zip` (the artifact of a Train run) that holds both. Files that are not
 * wanted are ignored, but a list with nothing usable is an error that says what was seen.
 */
export async function pickModelFiles(files) {
  const list = [...files];
  if (list.length === 0) throw new FilesError("no files were given");
  let weights = null;
  let weightsName = null;
  let tokenizer = null;
  let tokenizerName = null;
  for (const file of list) {
    const name = file.name;
    if (name.toLowerCase().endsWith(".zip")) {
      const packed = await bytesOf(file);
      const w = await findFirst(packed, WEIGHTS);
      const t = await findInZip(packed, TOKENIZER);
      if (w && weights === null) {
        weights = w.data;
        weightsName = `${name}: ${w.name}`;
      }
      if (t && tokenizer === null) {
        tokenizer = decodeText(t, `${name}: ${TOKENIZER}`);
        tokenizerName = `${name}: ${TOKENIZER}`;
      }
    } else if (WEIGHTS.includes(name) || (weights === null && name.endsWith(".safetensors"))) {
      weights = await bytesOf(file);
      weightsName = name;
    } else if (name === TOKENIZER || (tokenizer === null && name.endsWith(".txt"))) {
      tokenizer = decodeText(await bytesOf(file), name);
      tokenizerName = name;
    }
  }
  if (weights === null || tokenizer === null) {
    const missing = [weights === null ? "weights.safetensors" : null, tokenizer === null ? "tokenizer.txt" : null]
      .filter(Boolean)
      .join(" and ");
    const seen = list.map((f) => f.name).join(", ");
    throw new FilesError(
      `no ${missing} among the files given (${seen}). Give the two files of a run, or the .zip of a Train run's artifact.`,
    );
  }
  return { weights, tokenizer, weightsName, tokenizerName };
}

async function findFirst(packed, names) {
  for (const name of names) {
    const data = await findInZip(packed, name);
    if (data) return { name, data };
  }
  return null;
}
