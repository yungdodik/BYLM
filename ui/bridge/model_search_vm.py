"""ModelSearchVM — the HuggingFace Hub model-search browser (MVVM).

Extracted verbatim from NewProjectVM (where it first lived, backing the New
Project wizard's Model step) so the Inference page can browse the same Hub
search without touching the wizard. Two independent instances exist side by
side (see main.py): the wizard's own (pinned to its 3 built-in models) and a
second `modelSearch` instance for Inference (no pinned models) — each has its
own search state, so browsing on one page never disturbs the other.

Registered as the context property "modelSearch" for Inference; NewProjectVM
holds a private instance of its own and delegates its (unchanged) slot names
to it so ui/pages/wizard/ModelStep.qml keeps working without modification.
"""

from PyQt6.QtCore import QObject, pyqtSlot, pyqtProperty, pyqtSignal

from ui.bridge.jobs import run_job


class ModelSearchVM(QObject):
    modelSearchBusyChanged = pyqtSignal()  # a live HF Hub search is in flight
    errorChanged = pyqtSignal()            # a search failed (see `error`)

    # How many models are shown at once, and how many one search fetches. One
    # network call per search, paged locally — the Hub API has no page offset,
    # so anything else would re-fetch the whole list to reach page 2.
    MODEL_PAGE_SIZE = 25
    MODEL_SEARCH_LIMIT = 200

    def __init__(self, pinned_catalog=None, parent=None, for_training=True):
        """`pinned_catalog` is a dict of key -> {name, description, ...}, the
        same shape as NewProjectVM.PRETRAINED_MODELS — models that ship with
        the app and always show above live search results. Defaults to none
        (e.g. the Inference page's instance pins nothing).

        `for_training` says which page this instance is: the wizard's model
        step (True) refuses models that can't be fine-tuned, Inference (False)
        only refuses ones that can't be loaded. It belongs on the instance
        rather than on each call because it never varies within a page."""
        super().__init__(parent)
        self._pinned_catalog = pinned_catalog or {}
        self._for_training = for_training
        # Live HF Hub model search — machine/session-wide for THIS instance:
        # model_catalog accumulates every row ever seen (by repo id) so
        # callers (gating/preview) can look one up long after the search that
        # found it. Public (no leading underscore) because NewProjectVM's
        # the Model step's rule (wizard_rules.validate_model) and its preview
        # read it directly for gating.
        self._model_search_busy = False
        self._model_search_rows = []       # rows from the LATEST completed query
        self.model_catalog = {}            # repo_id -> search-result row (ever seen)
        self._model_page = 0                # which page of results the list shows
        self._model_fetched = 0             # how many rows the last search asked for
        self._error = ""

    def _pinned_rows(self):
        """The models that ship with the app, in the same shape a Hub search
        row has (plus `pinned`, so the UI can sort them above live results)."""
        return [{"id": k, "name": v["name"], "description": v.get("description", ""),
                 "downloads": 0, "likes": 0, "supported": True, "reason": "",
                 "pinned": True}
                for k, v in self._pinned_catalog.items()]

    @pyqtProperty(bool, notify=modelSearchBusyChanged)
    def modelSearchBusy(self):
        return self._model_search_busy

    @pyqtProperty(str, notify=errorChanged)
    def error(self):
        """Last search failure, e.g. offline. Empty when the last search
        (if any) succeeded. NewProjectVM forwards this into its own `error`
        channel; a standalone browser can bind to it directly."""
        return self._error

    @pyqtSlot(str, bool, result="QVariantList")
    def searchModels(self, query, hide_unsupported):
        """Live HF Hub search backing the Model step's search box.

        Runs off the UI thread (a Hub search is a real network call). This
        slot itself returns immediately — the pinned rows plus whatever the
        LAST completed search found — and kicks off a fresh search if one
        isn't already in flight. When the search lands, `modelSearchBusy`
        goes back to false and QML picks up the new rows with `modelRows()`.

        Call this ONLY to start a search (typing, toggling the filter). Reading
        it back is `modelRows`: this one has a side effect, so re-calling it
        when the search finishes would start another one, and that one's finish
        would start another — a network loop with no exit.
        # ponytail: one search in flight at a time, no query-keyed queue —
        # good enough for a single search box; add debouncing/queueing only if
        # rapid retyping is observed to drop queries on the floor.
        """
        if not self._model_search_busy:
            self._start_model_search(query)
        return self.modelRows(hide_unsupported)

    def _all_rows(self, hide_unsupported):
        rows = self._pinned_rows() + list(self._model_search_rows)
        if hide_unsupported:
            rows = [r for r in rows if r.get("supported", True)]
        return rows

    @pyqtSlot(bool, result="QVariantList")
    def modelRows(self, hide_unsupported):
        """One page of rows. Pure — never starts a search.

        Filtering happens BEFORE paging, so hiding unsupported models leaves
        full pages rather than gap-toothed ones.
        """
        rows = self._all_rows(hide_unsupported)
        # A filter change can strip enough rows to leave the current page past
        # the end; slide back rather than showing nothing.
        while self._model_page > 0 and self._model_page * self.MODEL_PAGE_SIZE >= len(rows):
            self._model_page -= 1
        start = self._model_page * self.MODEL_PAGE_SIZE
        return rows[start:start + self.MODEL_PAGE_SIZE]

    @pyqtSlot(bool, result=int)
    def modelPageCount(self, hide_unsupported):
        total = len(self._all_rows(hide_unsupported))
        return max(1, -(-total // self.MODEL_PAGE_SIZE))   # ceiling division

    @pyqtProperty(int, notify=modelSearchBusyChanged)
    def modelPage(self):
        """Zero-based page the list is showing."""
        return self._model_page

    @pyqtSlot(int, bool)
    def setModelPage(self, page, hide_unsupported):
        last = self.modelPageCount(hide_unsupported) - 1
        self._model_page = max(0, min(int(page), last))
        self.modelSearchBusyChanged.emit()

    @pyqtSlot(result=bool)
    def canFetchMoreModels(self):
        """True while the Hub still has results we haven't asked for.

        A short answer means we reached the end — the app asked for N and got
        fewer than N back.
        """
        return len(self._model_search_rows) >= self._model_fetched

    @pyqtSlot(str)
    def fetchMoreModels(self, query):
        """Ask for another batch and append it to the list.

        # ponytail: re-runs the search with a bigger limit rather than holding
        # the Hub's lazy iterator open across threads — one extra round trip per
        # batch, against real complexity in keeping a generator alive on a
        # worker. Hold the iterator only if the re-fetch becomes noticeable.
        """
        if self._model_search_busy:
            return
        self._model_fetched += self.MODEL_SEARCH_LIMIT
        self._start_model_search(query, keep_page=True)

    def _start_model_search(self, query, keep_page=False):
        self._model_search_busy = True
        if not keep_page:
            # A new search starts at page one; asking for MORE of the same
            # search must leave the user where they were standing.
            self._model_page = 0
            self._model_fetched = self.MODEL_SEARCH_LIMIT
        self.modelSearchBusyChanged.emit()
        want = self._model_fetched
        for_training = self._for_training

        def work():
            from backend.pretrained_manager import search_models
            return search_models(query, limit=want, for_training=for_training)

        def done(ok, message, result):
            self._model_search_busy = False
            if ok:
                for row in result:
                    self.model_catalog[row["id"]] = row
                self._model_search_rows = result
            else:
                # Never raise into QML — surface through the `error` property
                # and fall back to just the pinned rows.
                self._model_search_rows = []
                self._error = f"Couldn't search HuggingFace for models: {message}"
                self.errorChanged.emit()
            self.modelSearchBusyChanged.emit()

        run_job(self, work, done)
