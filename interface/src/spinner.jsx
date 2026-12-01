export function Spinner() {
  return (
    <div className="spin" aria-hidden="true">
      {Array.from({ length: 8 }, (_, i) => (
        <i key={i} style={{ transform: `rotate(${i * 45}deg)`, opacity: 0.22 + (i / 7) * 0.78 }} />
      ))}
    </div>
  );
}
