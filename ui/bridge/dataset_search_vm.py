"""DatasetSearchVM — the HuggingFace Hub dataset-search browser (MVVM).

The dataset-side twin of ui/bridge/model_search_vm.py: same paging, same
"one search in flight, results arrive later through busyChanged" shape. The
wizard's Dataset step keeps its hand-picked catalog for beginners and uses this
to browse everything else.

Registered as the context property "datasetSearch" in main.build_engine.

Two off-thread jobs, because they cost very different amounts of time:
  * searchDatasets() — one Hub call for a page of rows.
  * inspect()        — the real check for ONE dataset the user clicked, which
                       is what fills `details` (columns, rows, size, warning).
"""

from PyQt6.QtCore import QObject, pyqtSlot, pyqtProperty, pyqtSignal

from ui.bridge.jobs import run_job


class DatasetSearchVM(QObject):
    busyChanged = pyqtSignal()        # a live Hub search is in flight
    detailsChanged = pyqtSignal()     # the inspected dataset's facts changed
    errorChanged = pyqtSignal()       # a search failed (see `error`)

    # Same numbers as the model browser: one network call per search, paged
    # locally, because the Hub API has no page offset.
    PAGE_SIZE = 25
    SEARCH_LIMIT = 200

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False
        self._rows = []          # rows from the LATEST completed query
        self._page = 0
        self._fetched = 0
        self._error = ""
        self._details = {}       # inspect() result for the selected dataset
        self._inspecting = ""    # dataset id whose inspection is in flight

    # ---- state ------------------------------------------------------------
    @pyqtProperty(bool, notify=busyChanged)
    def busy(self):
        return self._busy

    @pyqtProperty(str, notify=errorChanged)
    def error(self):
        """Last search failure, e.g. offline. Empty when the last search
        (if any) succeeded."""
        return self._error

    @pyqtProperty("QVariantMap", notify=detailsChanged)
    def details(self):
        """What the last inspected dataset really contains — the shape
        backend.dataset_search.inspect_dataset returns, plus `checking` while
        the answer is still on its way."""
        return dict(self._details)

    # ---- search -----------------------------------------------------------
    @pyqtSlot(str, bool, result="QVariantList")
    def searchDatasets(self, query, hide_unsupported):
        """Start a search AND return what the LAST completed one found.

        Call this only to START a search (typing, toggling the filter).
        Reading rows back is `datasetRows`: this one has a side effect, so
        re-calling it when a search lands would start another one forever.
        """
        if not self._busy:
            self._start_search(query)
        return self.datasetRows(hide_unsupported)

    def _all_rows(self, hide_unsupported):
        rows = list(self._rows)
        if hide_unsupported:
            rows = [r for r in rows if r.get("supported", True)]
        return rows

    @pyqtSlot(bool, result="QVariantList")
    def datasetRows(self, hide_unsupported):
        """One page of rows. Pure — never starts a search."""
        rows = self._all_rows(hide_unsupported)
        while self._page > 0 and self._page * self.PAGE_SIZE >= len(rows):
            self._page -= 1
        start = self._page * self.PAGE_SIZE
        return rows[start:start + self.PAGE_SIZE]

    @pyqtSlot(bool, result=int)
    def pageCount(self, hide_unsupported):
        total = len(self._all_rows(hide_unsupported))
        return max(1, -(-total // self.PAGE_SIZE))   # ceiling division

    @pyqtProperty(int, notify=busyChanged)
    def page(self):
        """Zero-based page the list is showing."""
        return self._page

    @pyqtSlot(int, bool)
    def setPage(self, page, hide_unsupported):
        last = self.pageCount(hide_unsupported) - 1
        self._page = max(0, min(int(page), last))
        self.busyChanged.emit()

    @pyqtSlot(result=bool)
    def canFetchMore(self):
        """True while the Hub still has results we haven't asked for."""
        return len(self._rows) >= self._fetched

    @pyqtSlot(str)
    def fetchMore(self, query):
        """Ask for a bigger batch and show it (same round-trip trade as the
        model browser: re-run the search rather than hold a Hub iterator open
        across threads)."""
        if self._busy:
            return
        self._fetched += self.SEARCH_LIMIT
        self._start_search(query, keep_page=True)

    def _start_search(self, query, keep_page=False):
        self._busy = True
        if not keep_page:
            self._page = 0
            self._fetched = self.SEARCH_LIMIT
        self.busyChanged.emit()
        want = self._fetched

        def work():
            from backend.dataset_search import search_datasets
            return search_datasets(query, limit=want)

        def done(ok, message, result):
            self._busy = False
            if ok:
                self._rows = result
            else:
                # Never raise into QML — surface through `error` and show an
                # empty list rather than a half-broken one.
                self._rows = []
                self._error = f"Couldn't search HuggingFace for datasets: {message}"
                self.errorChanged.emit()
            self.busyChanged.emit()

        run_job(self, work, done)

    # ---- the real check for one dataset ------------------------------------
    @pyqtSlot(str)
    @pyqtSlot(str, str)
    def inspect(self, dataset_id, config=""):
        """Look up what this dataset actually contains, off the UI thread.

        Takes 1-3 seconds and downloads none of the data. The answer lands in
        `details`; while it is on its way `details.checking` is true so the step
        can say so instead of looking frozen.
        """
        selection = f"{dataset_id}|{config}"
        if self._inspecting == selection and self._details.get("checking"):
            return                                  # same one already on its way
        self._inspecting = selection
        self._details = {"id": dataset_id, "config": config, "checking": True,
                         "supported": False, "reason": "", "warning": ""}
        self.detailsChanged.emit()

        def work():
            from backend.dataset_search import inspect_dataset
            return inspect_dataset(dataset_id, config or None)

        def done(ok, message, result):
            if self._inspecting != selection:
                return                              # superseded by a newer click
            if ok:
                self._details = dict(result, checking=False)
            else:
                # inspect_dataset swallows its own failures, so this only fires
                # if something outside it broke. Still never raise into QML.
                self._details = {
                    "id": dataset_id, "config": config, "checking": False,
                    "supported": False, "warning": "",
                    "reason": "This dataset couldn't be checked. "
                              "Check your internet connection and try again.",
                    "detail": message,
                }
            self.detailsChanged.emit()

        run_job(self, work, done)

    @pyqtSlot(str, str, result=str)
    def selectionFor(self, dataset_id, config):
        """The single string the wizard stores for a chosen dataset — the repo
        id, plus the chosen version when the collection has several."""
        from backend.dataset_search import join_dataset_id
        return join_dataset_id(dataset_id, config or None)
