import { useEffect, useState } from "react";
import { getPanel, postReview } from "./api.js";
import { Clinician } from "./clinician.jsx";
import { Patient } from "./patient.jsx";
import { Spinner } from "./spinner.jsx";

export default function App() {
  const [panel, setPanel] = useState(null);
  const [offline, setOffline] = useState(false);
  const [view, setView] = useState("clinician");
  const [id, setId] = useState(null);

  function load() {
    setOffline(false);
    getPanel()
      .then((next) => {
        setPanel(next);
        setId((current) => current ?? next.patients[0].id);
      })
      .catch(() => setOffline(true));
  }

  useEffect(load, []);

  function merge(updated) {
    setPanel((current) => ({
      ...current,
      patients: current.patients.map((item) => (item.id === updated.id ? updated : item)),
    }));
  }

  const person = panel?.patients.find((item) => item.id === id) ?? null;

  async function review(month, verdict) {
    if (!person) return;
    merge({
      ...person,
      months: person.months.map((item) => (item.month === month ? { ...item, review: verdict } : item)),
    });
    try {
      merge(await postReview(person.id, month, verdict));
    } catch {
      /* the click already landed; a failed write leaves the last server copy on the next load */
    }
  }

  return (
    <div className={view === "patient" ? "app patient-on" : "app"}>
      <div className="atmosphere" />
      <div className="vignette" />
      <div className="grain" aria-hidden="true" />
      <div className="shell">
        {!person ? (
          <Splash offline={offline} onRetry={load} />
        ) : (
          <>
            <header>
              <div className="toggle" role="radiogroup" aria-label="View">
                {["clinician", "patient"].map((item) => (
                  <button
                    key={item}
                    type="button"
                    role="radio"
                    aria-checked={view === item}
                    className={view === item ? "chip on" : "chip"}
                    onClick={() => setView(item)}
                  >
                    {item}
                  </button>
                ))}
              </div>
            </header>
            {view === "patient" && (
              <div className="pills">
                {panel.patients.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    className={item.id === id ? "chip on" : "chip"}
                    aria-pressed={item.id === id}
                    onClick={() => setId(item.id)}
                  >
                    {item.id}
                  </button>
                ))}
              </div>
            )}
            <div key={view} className="view-slot">
              {view === "clinician" ? (
                <Clinician
                  patients={panel.patients}
                  patient={person}
                  scales={panel.scales}
                  onSelect={setId}
                  onReview={review}
                />
              ) : (
                <Patient key={person.id} patientId={person.id} scales={panel.scales} onResult={merge} />
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function Splash({ offline, onRetry }) {
  if (!offline) {
    return (
      <div className="splash">
        <Spinner />
      </div>
    );
  }
  return (
    <button type="button" className="splash chip" onClick={onRetry}>
      Offline
    </button>
  );
}

