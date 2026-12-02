import type { EntryContext, EntryType } from "../../types/workbench";

const labels = { platform: "平台", shop: "店铺", product: "商品", order: "订单" } satisfies Record<EntryType, string>;

export function entryEntity(entry: EntryContext) {
  switch (entry.entry_type) {
    case "platform": return "平台";
    case "shop": return entry.shop_id;
    case "product": return entry.product_id;
    case "order": return entry.order_id;
  }
}

export function EntrySwitcher({ entries, value, onChange }: {
  entries: EntryContext[]; value: EntryContext; onChange: (entry: EntryContext) => void;
}) {
  const select = (index: number) => {
    const entry = entries[index];
    if (entry) onChange(entry);
  };
  return <div className="entry-switcher">
    <label>会话入口<select value={value.entry_type}
      onChange={e => select(entries.findIndex(entry => entry.entry_type === e.target.value))}>
      {Object.entries(labels).map(([type, title]) => <option key={type} value={type}
        disabled={!entries.some(entry => entry.entry_type === type)}>{title}</option>)}
    </select></label>
    {value.entry_type !== "platform" && <label>入口实体<select value={entries.indexOf(value)}
      onChange={e => select(Number(e.target.value))}>
      {entries.map((entry, index) => entry.entry_type === value.entry_type &&
        <option key={index} value={index}>{entryEntity(entry)}{entry.sku_id && " · " + entry.sku_id}{entry.item_id && " · " + entry.item_id}</option>)}
    </select></label>}
  </div>;
}
