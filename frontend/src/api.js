async function request(path, options) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body.detail === "string" ? body.detail : res.statusText;
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return body;
}

export const getHealth = () => request("/api/health");
export const getSpecifications = () => request("/api/specifications");

export const ask = ({ question, mode, specification }) =>
  request("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode, specification: specification || null }),
  });
