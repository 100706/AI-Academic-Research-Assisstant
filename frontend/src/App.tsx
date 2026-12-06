import React, { useCallback, useEffect, useState } from "react";
import { useTheme } from "./hooks/useTheme";
import { AppLayout } from "./layouts/AppLayout";
import { ChatPage } from "./pages/ChatPage";
import { CollectionsPage } from "./pages/CollectionsPage";
import { ComparisonPage } from "./pages/ComparisonPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DocumentsPage } from "./pages/DocumentsPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SummariesPage } from "./pages/SummariesPage";
import { api } from "./services/api";
import type {
  ChatSessionSummary,
  CollectionItem,
  DocumentItem,
  NavSection,
  SystemInfo,
} from "./types/api";

export const App: React.FC = () => {
  const { darkMode, toggleTheme } = useTheme();
  const [activeSection, setActiveSection] = useState<NavSection>("dashboard");
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingSamples, setLoadingSamples] = useState(false);

  const refreshAll = useCallback(async () => {
    try {
      const [sys, docs, cols, hist] = await Promise.all([
        api.getSystemInfo(),
        api.listDocuments(),
        api.listCollections(),
        api.getChatHistory(),
      ]);
      setSystemInfo(sys);
      setDocuments(docs.documents);
      setCollections(cols);
      setSessions(hist.sessions);
    } catch {
      // Backend may still be starting
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handleLoadSamples = async () => {
    setLoadingSamples(true);
    try {
      await api.loadSamplePapers();
      await refreshAll();
    } finally {
      setLoadingSamples(false);
    }
  };

  return (
    <AppLayout
      activeSection={activeSection}
      onNavigate={setActiveSection}
      darkMode={darkMode}
      onToggleTheme={toggleTheme}
      systemInfo={systemInfo}
    >
      {activeSection === "dashboard" && (
        <DashboardPage
          systemInfo={systemInfo}
          documents={documents}
          collections={collections}
          sessions={sessions}
          loading={loading}
          onNavigate={setActiveSection}
          onLoadSamples={handleLoadSamples}
          loadingSamples={loadingSamples}
        />
      )}
      {activeSection === "papers" && (
        <DocumentsPage
          documents={documents}
          collections={collections}
          onRefresh={refreshAll}
        />
      )}
      {activeSection === "collections" && (
        <CollectionsPage
          collections={collections}
          documents={documents}
          onRefresh={refreshAll}
        />
      )}
      {activeSection === "chat" && (
        <ChatPage
          documents={documents}
          collections={collections}
          defaultTopK={systemInfo?.default_top_k ?? 5}
          onSessionsChange={setSessions}
        />
      )}
      {activeSection === "compare" && <ComparisonPage documents={documents} />}
      {activeSection === "summaries" && <SummariesPage documents={documents} />}
      {activeSection === "evaluation" && <EvaluationPage />}
      {activeSection === "settings" && (
        <SettingsPage
          systemInfo={systemInfo}
          darkMode={darkMode}
          onToggleTheme={toggleTheme}
          onRefreshSystem={refreshAll}
        />
      )}
    </AppLayout>
  );
};

export default App;
