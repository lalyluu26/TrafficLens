import type { Collection } from "../../types";
import { service } from "../../services";
import { useFeedback } from "../../app/Feedback";
import { Button, Field } from "../ui/primitives";
function CollectionForm({ collection }: { collection?: Collection }) {
  const ui = useFeedback();
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const d = new FormData(e.currentTarget);
        void ui.attempt(async () => {
          await service.command({
            type: "collection.save",
            id: collection?.id,
            name: String(d.get("name")),
            description: String(d.get("description")),
          });
          const id =
            collection?.id || service.getSnapshot().collections.at(-1)?.id;
          if (id)
            await service.command({
              type: "ui.update",
              patch: { collection: id },
            });
        }, "Đã lưu bộ sưu tập.");
      }}
    >
      <Field label="Tên bộ sưu tập *">
        <input
          name="name"
          required
          maxLength={80}
          placeholder="Ví dụ: Xe tải cần xem lại"
          defaultValue={collection?.name}
        />
      </Field>
      <Field label="Mô tả">
        <textarea
          name="description"
          rows={3}
          maxLength={300}
          placeholder="Ghi ngắn mục đích của nhóm"
          defaultValue={collection?.description}
        />
      </Field>
      <div className="actions">
        <Button onClick={ui.close}>Hủy</Button>
        <Button type="submit" variant="primary">
          {collection ? "Lưu thay đổi" : "Tạo bộ sưu tập"}
        </Button>
      </div>
    </form>
  );
}
export function useCollectionDialogs() {
  const ui = useFeedback();
  return {
    edit: (collection?: Collection) =>
      ui.open({
        title: collection ? "Sửa bộ sưu tập" : "Tạo bộ sưu tập",
        body: <CollectionForm collection={collection} />,
      }),
    remove: (collection: Collection) =>
      ui.open({
        title: "Xóa bộ sưu tập",
        body: (
          <p>
            Xóa nhóm <strong>{collection.name}</strong>? Các kết quả vẫn nằm
            trong Tất cả đã lưu.
          </p>
        ),
        footer: (
          <>
            <Button onClick={ui.close}>Hủy</Button>
            <Button
              variant="danger"
              onClick={() =>
                void ui.attempt(async () => {
                  await service.command({
                    type: "collection.delete",
                    id: collection.id,
                  });
                  await service.command({
                    type: "ui.update",
                    patch: { collection: "all" },
                  });
                }, "Đã xóa nhóm. Các kết quả đã lưu vẫn được giữ.")
              }
            >
              Xóa bộ sưu tập
            </Button>
          </>
        ),
      }),
  };
}
