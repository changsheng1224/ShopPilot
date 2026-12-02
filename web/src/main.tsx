import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { WorkbenchProvider } from "./state/workbenchStore";
import "./index.css";

const root = document.getElementById("root");
if (!root) throw new Error("工作台挂载节点不存在。");
createRoot(root).render(<StrictMode><WorkbenchProvider><App /></WorkbenchProvider></StrictMode>);
