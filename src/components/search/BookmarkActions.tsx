import { useTrafficLens } from "../../hooks/useTrafficLens";
import { service } from "../../services";
import { useFeedback } from "../../app/Feedback";
import { Button, Field } from "../ui/primitives";
export function useBookmarkActions() {
  const ui = useFeedback();
  return {
    toggle: (id: string) => {
      if (service.getSnapshot().saved.some((m) => m.id === id))
        ui.open({
          title: "Bỏ lưu kết quả",
          body: (
            <p>
              Kết quả này sẽ được bỏ khỏi Tất cả đã lưu và các bộ sưu tập. Video
              nguồn và dữ liệu camera vẫn được giữ.
            </p>
          ),
          footer: (
            <>
              <Button onClick={ui.close}>Hủy</Button>
              <Button
                variant="danger"
                onClick={() =>
                  void ui.attempt(
                    () => service.command({ type: "saved.remove", id }),
                    "Đã bỏ lưu kết quả.",
                  )
                }
              >
                Bỏ lưu
              </Button>
            </>
          ),
        });
      else
        void ui.attempt(
          () => service.command({ type: "saved.add", id }),
          "Đã lưu vào Kho cá nhân.",
          false,
        );
    },
    note: (id: string) =>
      ui.open({ title: "Ghi chú kết quả", body: <NoteForm id={id} /> }),
    collections: (id: string) =>
      ui.open({
        title: "Thêm vào bộ sưu tập",
        body: <AssignCollections id={id} />,
      }),
  };
}
function NoteForm({ id }: { id: string }) {
  const s = useTrafficLens(),
    ui = useFeedback(),
    m = s.saved.find((m) => m.id === id);
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void ui.attempt(
          () =>
            service.command({
              type: "saved.note",
              id,
              note: String(new FormData(e.currentTarget).get("note")),
            }),
          "Đã lưu ghi chú.",
        );
      }}
    >
      <Field
        label="Ghi chú"
        hint="Ghi chú dùng chung cho kết quả ở mọi bộ sưu tập."
      >
        <textarea
          name="note"
          rows={5}
          maxLength={1000}
          defaultValue={m?.note}
          placeholder="Ghi điều bạn muốn nhớ về đoạn video này"
        />
      </Field>
      <div className="actions">
        <Button onClick={ui.close}>Hủy</Button>
        <Button variant="primary" type="submit">
          Lưu ghi chú
        </Button>
      </div>
    </form>
  );
}
function AssignCollections({ id }: { id: string }) {
  const s = useTrafficLens(),
    ui = useFeedback(),
    m = s.saved.find((m) => m.id === id);
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const ids = new FormData(e.currentTarget)
          .getAll("collection")
          .map(String);
        void ui.attempt(
          () =>
            service.command({
              type: "saved.collections",
              id,
              collectionIds: ids,
            }),
          "Đã cập nhật nhóm của kết quả.",
        );
      }}
    >
      <p>
        Chọn các nhóm chứa kết quả này. Kết quả luôn có trong Tất cả đã lưu.
      </p>
      <div className="source-picker">
        {s.collections.length ? (
          s.collections.map((c) => (
            <label className="check-row source-option" key={c.id}>
              <input
                type="checkbox"
                name="collection"
                value={c.id}
                defaultChecked={m?.collectionIds.includes(c.id)}
              />
              <span>{c.name}</span>
            </label>
          ))
        ) : (
          <p>Chưa có bộ sưu tập. Tạo nhóm từ Kho cá nhân trước.</p>
        )}
      </div>
      <div className="actions">
        <Button onClick={ui.close}>Hủy</Button>
        <Button
          variant="primary"
          type="submit"
          disabled={!s.collections.length}
        >
          Lưu lựa chọn
        </Button>
      </div>
    </form>
  );
}
