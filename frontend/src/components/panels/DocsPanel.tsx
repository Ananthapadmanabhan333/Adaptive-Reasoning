import React, { useEffect, useState } from "react";
import { BookOpen, FileText } from "lucide-react";
import { api } from "../../api/client";
import type { DocContent, DocMeta } from "../../types/api";
import { ErrorState, LabCard, LoadingState, SectionHeader, StatusBadge } from "../ui/Primitives";

function SimpleMarkdownView({ content }: { content: string }) {
  const lines = content.split("\n");
  const elements: React.ReactNode[] = [];
  let inCode = false;
  let codeLines: string[] = [];

  lines.forEach((rawLine, i) => {
    const line = rawLine.replace(/\r$/, "");
    if (line.trim().startsWith("```")) {
      if (inCode) {
        elements.push(
          <pre
            key={`code-${i}`}
            className="my-3 overflow-x-auto rounded-md border border-lab-border bg-lab-bg p-3 font-mono text-[11px] leading-relaxed text-lab-text"
          >
            {codeLines.join("\n")}
          </pre>
        );
        codeLines = [];
        inCode = false;
      } else {
        inCode = true;
      }
      return;
    }
    if (inCode) {
      codeLines.push(line);
      return;
    }
    if (line.startsWith("# ")) {
      elements.push(
        <h1 key={i} className="mb-3 mt-1 text-xl font-semibold tracking-tight text-lab-text">
          {line.slice(2)}
        </h1>
      );
    } else if (line.startsWith("## ")) {
      elements.push(
        <h2 key={i} className="mb-2 mt-6 border-b border-lab-border pb-1.5 text-base font-semibold text-lab-text">
          {line.slice(3)}
        </h2>
      );
    } else if (line.startsWith("### ")) {
      elements.push(
        <h3 key={i} className="mb-1.5 mt-4 text-sm font-semibold text-lab-blue">
          {line.slice(4)}
        </h3>
      );
    } else if (line.startsWith("> ")) {
      elements.push(
        <blockquote
          key={i}
          className="my-2.5 border-l-2 border-lab-violet bg-lab-elevated/40 px-3.5 py-2 text-xs leading-relaxed text-lab-text"
        >
          {line.slice(2)}
        </blockquote>
      );
    } else if (line.startsWith("|")) {
      elements.push(
        <div key={i} className="overflow-x-auto font-mono text-[11px] leading-6 text-lab-muted">
          {line}
        </div>
      );
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      elements.push(
        <li key={i} className="ml-4 list-disc text-xs leading-relaxed text-lab-muted">
          {line.slice(2)}
        </li>
      );
    } else if (line.trim() === "---") {
      elements.push(<hr key={i} className="my-4 border-lab-border" />);
    } else if (line.trim().length > 0) {
      elements.push(
        <p key={i} className="my-1.5 text-xs leading-relaxed text-lab-muted">
          {line}
        </p>
      );
    }
  });

  return <div className="space-y-0.5">{elements}</div>;
}

export function DocsPanel() {
  const [docs, setDocs] = useState<DocMeta[]>([]);
  const [selectedId, setSelectedId] = useState<string>("problem_statement");
  const [docContent, setDocContent] = useState<DocContent | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listDocs()
      .then((res) => {
        setDocs(res.documents);
        if (res.documents.length > 0 && !res.documents.some((d) => d.id === selectedId)) {
          setSelectedId(res.documents[0].id);
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to list research documents."));
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setLoading(true);
    setError(null);
    api
      .readDoc(selectedId)
      .then(setDocContent)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load document."))
      .finally(() => setLoading(false));
  }, [selectedId]);

  const categories = Array.from(new Set(docs.map((d) => d.category)));

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Research Documentation Archive"
        title="Scientific Proposal, Methodology, Results & Reproducibility"
        description="Read all verified research foundation documents, mathematical formulations, ablation audits, and reproducibility guides directly from the repository."
      />

      <div className="grid gap-5 lg:grid-cols-12">
        <LabCard title="Document Index" className="lg:col-span-4">
          <div className="space-y-4">
            {categories.map((cat) => (
              <div key={cat}>
                <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-lab-blue">
                  {cat}
                </div>
                <div className="space-y-1">
                  {docs
                    .filter((d) => d.category === cat)
                    .map((d) => (
                      <button
                        key={d.id}
                        onClick={() => setSelectedId(d.id)}
                        className={`flex w-full items-center gap-2 rounded px-2.5 py-2 text-left text-xs transition ${
                          selectedId === d.id
                            ? "border border-lab-blue/40 bg-lab-elevated text-lab-text"
                            : "text-lab-muted hover:bg-lab-elevated/40 hover:text-lab-text"
                        }`}
                      >
                        <FileText className="h-3.5 w-3.5 shrink-0 text-lab-subtle" />
                        <span className="truncate">{d.title}</span>
                      </button>
                    ))}
                </div>
              </div>
            ))}
          </div>
        </LabCard>

        <LabCard
          title={docContent?.title ?? "Document Reader"}
          rightSlot={
            docContent && (
              <StatusBadge label={docContent.category} tone="violet" />
            )
          }
          className="lg:col-span-8"
        >
          {loading && <LoadingState message="Reading verified repository document..." />}
          {error && <ErrorState message={error} />}
          {!loading && !error && docContent && (
            <div className="max-h-[72vh] overflow-y-auto pr-2">
              <div className="mb-3 flex items-center gap-2 font-mono text-[11px] text-lab-subtle">
                <BookOpen className="h-3.5 w-3.5" />
                Served verbatim from docs/ · allowlist id: {docContent.id}
              </div>
              <SimpleMarkdownView content={docContent.content} />
            </div>
          )}
        </LabCard>
      </div>
    </div>
  );
}
