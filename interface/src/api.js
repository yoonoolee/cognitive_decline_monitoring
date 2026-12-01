async function request(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "request failed");
  return data;
}

const post = (url, body) =>
  request(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const getPanel = () => request("/api/panel");
export const getNext = (id) => request(`/api/next?patient=${id}`);
export const postReview = (patient, month, review) => post("/api/review", { patient, month, review });
export const postCheckin = (body) => post("/api/checkin", body);
