// Calls to the local server. Every call carries the token of this run.

const KEY = "dendro-token";

let token = takeToken();

/** The address that the server prints holds the token once. It moves out of sight right away. */
function takeToken() {
  const found = location.hash.match(/^#token=([\w-]+)$/);
  if (found) {
    localStorage.setItem(KEY, found[1]);
    history.replaceState(null, "", "#/");
  }
  return localStorage.getItem(KEY) ?? "";
}

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function send(method, path, { body, signal, keepalive = false } = {}) {
  const headers = { "X-Dendro-Token": token };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response;
  try {
    response = await fetch(path, { method, headers, body: body && JSON.stringify(body), signal, keepalive });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(0, "offline", "The workbench does not answer. Check that it still runs in the terminal.");
  }
  if (response.ok) return response;
  if (response.status === 401) {
    // Another page may know the token of a newer run.
    const newer = localStorage.getItem(KEY) ?? "";
    if (newer !== token) {
      token = newer;
      return send(method, path, { body, signal, keepalive });
    }
  }
  throw await problem(response);
}

async function problem(response) {
  try {
    const { error } = await response.json();
    return new ApiError(response.status, error.code, error.message);
  } catch {
    return new ApiError(response.status, "unknown", `The workbench answered with the code ${response.status}.`);
  }
}

export const get = async (path, options) => (await send("GET", path, options)).json();
export const post = async (path, body = {}, options) => (await send("POST", path, { ...options, body })).json();
export const put = async (path, body, options) => (await send("PUT", path, { ...options, body })).json();
export const text = async (path, options) => (await send("GET", path, options)).text();
export const picture = async (path, options) => createImageBitmap(await (await send("GET", path, options)).blob());
export const pictureAddress = async (path, options) =>
  URL.createObjectURL(await (await send("GET", path, options)).blob());

/** Send a file and report the share that has arrived. */
export function upload(file, onProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/scans?name=${encodeURIComponent(file.name)}`);
    request.setRequestHeader("X-Dendro-Token", token);
    request.upload.onprogress = (event) => event.lengthComputable && onProgress(event.loaded / event.total);
    request.onerror = () => reject(new ApiError(0, "offline", `The upload of ${file.name} stopped. Add it again.`));
    request.onload = () => {
      let reply = {};
      try {
        reply = JSON.parse(request.responseText);
      } catch {
        // The message below covers a reply that is not JSON.
      }
      if (request.status === 200) resolve(reply);
      else reject(new ApiError(request.status, reply.error?.code, reply.error?.message ?? `${file.name} was not added.`));
    };
    request.send(file);
  });
}

/** Wait for a background calculation. `onProgress` receives its messages. */
export async function finish(job, onProgress = () => {}) {
  for (let wait = 120; ; wait = Math.min(wait * 1.3, 1000)) {
    const state = await get(`/api/jobs/${job}`);
    if (state.state === "done") return state.result;
    if (state.state === "failed") throw new ApiError(500, "failed", state.message);
    if (state.state === "unavailable") throw new ApiError(501, "unavailable", state.message);
    onProgress(state.message, state.seconds);
    await new Promise((resolve) => setTimeout(resolve, wait));
  }
}
