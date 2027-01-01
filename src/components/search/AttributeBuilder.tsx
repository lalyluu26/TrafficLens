import { useState } from "react";
import {
  colorLabels,
  directionLabels,
  helmetLabels,
  roleLabels,
  vehicleLabels,
} from "../../data/labels";
import { Button, Field } from "../ui/primitives";

const blank = { role: "", shirt: "", helmet: "", color: "" };
const seats = ["1", "2", "3", "4", "5", "6"];
const types = ["motorcycle", "bicycle", "other", "car", "truck", "bus"];
const colors = Object.keys(colorLabels);
type Labels = Record<string, string>;

function choice(
  label: string,
  value: string,
  options: string[],
  labels: Labels,
  change: (v: string) => void,
) {
  return (
    <Field label={label}>
      <select value={value} onChange={(e) => change(e.target.value)}>
        <option value="">Không giới hạn</option>
        {options.map((k) => (
          <option key={k} value={k}>
            {labels[k] || k}
          </option>
        ))}
      </select>
    </Field>
  );
}

// The generated question remains editable and is saved by the existing history flow.
export function AttributeBuilder({
  apply,
}: {
  apply: (query: string) => void;
}) {
  const [kind, setKind] = useState("motorcycle");
  const [color, setColor] = useState("");
  const [direction, setDirection] = useState("");
  const [motion, setMotion] = useState("");
  const [count, setCount] = useState("");
  const [people, setPeople] = useState([blank]);
  const applicable = types.slice(0, 3).includes(kind);
  const active = applicable
    ? people.filter((p) => Object.values(p).some(Boolean))
    : [];
  const text = [
    vehicleLabels[kind],
    color && "màu " + colorLabels[color],
    motion,
    direction && directionLabels[direction].toLowerCase(),
    applicable && count && `chở ${count} người`,
    ...active.map((p) =>
      [
        roleLabels[p.role] || (p.role ? "người thứ " + p.role : "có người"),
        p.shirt && "áo " + colorLabels[p.shirt],
        p.helmet === "unknown"
          ? "chưa rõ có đội mũ"
          : p.helmet === "no_helmet"
            ? "không đội mũ"
            : p.helmet || p.color
              ? "đội mũ"
              : "",
        p.color && colorLabels[p.color],
      ]
        .filter(Boolean)
        .join(" "),
    ),
  ]
    .filter(Boolean)
    .join(" ");
  return (
    <details className="attribute-builder">
      <summary>Tạo câu tìm kiếm theo thuộc tính</summary>
      <div className="attribute-fields">
        <Field label="Loại xe">
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            {types.map((k) => (
              <option key={k} value={k}>
                {vehicleLabels[k]}
              </option>
            ))}
          </select>
        </Field>
        {choice("Màu xe", color, colors, colorLabels, setColor)}
        {choice(
          "Hướng",
          direction,
          Object.keys(directionLabels),
          directionLabels,
          setDirection,
        )}
        {choice(
          "Chuyển động",
          motion,
          ["đang di chuyển", "đứng yên"],
          {},
          setMotion,
        )}
        {applicable &&
          choice("Số người", count, [...seats, "không xác định"], {}, setCount)}
      </div>
      {applicable &&
        people.map((p, i) => {
          const update = (patch: Partial<typeof blank>) =>
            setPeople((rows) =>
              rows.map((row, j) => (i === j ? { ...row, ...patch } : row)),
            );
          return (
            <div className="attribute-fields" key={i}>
              {choice(
                "Vai trò / vị trí",
                p.role,
                ["driver", "passenger", ...seats],
                {
                  ...roleLabels,
                  ...Object.fromEntries(seats.map((k) => [k, "Người " + k])),
                },
                (role) => update({ role }),
              )}
              {choice("Màu áo", p.shirt, colors, colorLabels, (shirt) =>
                update({ shirt }),
              )}
              {choice(
                "Mũ bảo hiểm",
                p.helmet,
                Object.keys(helmetLabels),
                helmetLabels,
                (helmet) =>
                  update({ helmet, color: helmet === "helmet" ? p.color : "" }),
              )}
              {(!p.helmet || p.helmet === "helmet") &&
                choice("Màu mũ", p.color, colors, colorLabels, (color) =>
                  update({ color, helmet: color ? "helmet" : p.helmet }),
                )}
              <Button
                variant="ghost small"
                onClick={() =>
                  people.length === 1
                    ? update(blank)
                    : setPeople(people.filter((_, j) => i !== j))
                }
              >
                Bỏ điều kiện
              </Button>
            </div>
          );
        })}
      {applicable && people.length < 6 && (
        <Button
          variant="ghost small"
          onClick={() => setPeople([...people, blank])}
        >
          + Thêm người khác
        </Button>
      )}
      <div className="actions section-gap">
        <span className="small">{text}</span>
        <Button
          variant="secondary small"
          disabled={!!count && active.length > Number(count)}
          onClick={() => apply(text)}
        >
          Điền vào ô tìm kiếm
        </Button>
      </div>
      {count && active.length > Number(count) && (
        <p>Số người được mô tả vượt quá số người trên xe.</p>
      )}
    </details>
  );
}
