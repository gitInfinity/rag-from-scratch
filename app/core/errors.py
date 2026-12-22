class RAGError(Exception):
    """A failure the API can report to clients.

    `stage` says where it happened and `message` is safe to show clients.
    The original exception (if any) stays in __cause__ and goes to the logs only.
    """

    def __init__(self, stage: str, message: str, status_code: int = 500):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.status_code = status_code
