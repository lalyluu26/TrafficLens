import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { SearchResult } from "../../types";
import { RiderDetails } from "./RiderDetails";

function render(props: Partial<SearchResult>) {
  return renderToStaticMarkup(<RiderDetails result={props as SearchResult} />);
}

describe("Rider evidence", () => {
  it("shows independent shirt evidence while count, role and helmet remain unknown", () => {
    const html = render({
      riderStatus: "unknown",
      riders: [{ role: "unknown", observations: 3, shirtColor: "red", helmetStatus: "unknown" }],
    });
    expect(html).toContain("Người A");
    expect(html).toContain("đỏ");
    expect(html).toContain("Không xác định");
    expect(html).not.toContain("Người lái");
    expect(html).not.toContain("Không đội mũ");
  });

  it("distinguishes old, inapplicable and unknown records", () => {
    expect(render({})).toContain("Chưa xử lý");
    expect(render({ riderStatus: "not_applicable" })).toContain(
      "Không áp dụng",
    );
    expect(render({ riderStatus: "unknown" })).toContain("Không xác định");
  });

  it("keeps unknown roles and helmets distinct from a confirmed bare head", () => {
    const html = render({
      riderCount: 2,
      riderStatus: "known",
      riders: [
        { role: "unknown", observations: 3, helmetStatus: "unknown" },
        { role: "unknown", observations: 4, helmetStatus: "no_helmet" },
      ],
    });
    expect(html).toContain("Người A");
    expect(html).toContain("Không xác định");
    expect(html).toContain("Không đội mũ");
    expect(html).toContain("Không áp dụng");
    expect(html).not.toContain("Người lái");
    expect(html).not.toContain("tin cậy");
  });
});
