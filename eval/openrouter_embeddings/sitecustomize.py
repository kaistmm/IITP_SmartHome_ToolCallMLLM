"""Route SimuHome's get_cluster_doc embeddings to an OpenAI-compatible endpoint such as OpenRouter.

SimuHome's get_cluster_doc tool searches a FAISS index of the Matter cluster docs that was built
with OpenAI text-embedding-ada-002, using `langchain_openai.OpenAIEmbeddings()` with default
arguments, so out of the box it needs an OpenAI API key. eval/run_simuhome_eval.sh puts this
directory on PYTHONPATH when the embeddings should go through OpenRouter instead. Python imports
`sitecustomize` at start-up in every interpreter that inherits that environment (the `simuhome`
CLI, its spawned evaluation workers and the simulators), and this module replaces
`OpenAIEmbeddings` with a subclass whose *defaults* point at the configured endpoint. Arguments
passed explicitly by the caller still win. SimuHome's source code is not modified.

Environment variables:
    SIMUHOME_EMBEDDING_API_BASE  e.g. https://openrouter.ai/api/v1 (nothing happens if unset)
    SIMUHOME_EMBEDDING_API_KEY   API key for that endpoint
    SIMUHOME_EMBEDDING_MODEL     default: openai/text-embedding-ada-002 (same model as the index)
"""
import os


def _install() -> None:
    base_url = os.environ.get("SIMUHOME_EMBEDDING_API_BASE")
    if not base_url:
        return
    try:
        import langchain_openai
        import langchain_openai.embeddings as lc_embeddings
    except Exception:  # not a SimuHome interpreter
        return

    original = langchain_openai.OpenAIEmbeddings
    if original.__module__ == __name__:  # already installed
        return

    model = os.environ.get("SIMUHOME_EMBEDDING_MODEL", "openai/text-embedding-ada-002")
    api_key = os.environ.get("SIMUHOME_EMBEDDING_API_KEY")

    class OpenAIEmbeddings(original):  # keeps the class name of the original
        def __init__(self, **kwargs):
            kwargs.setdefault("model", model)
            kwargs.setdefault("base_url", base_url)
            if api_key:
                kwargs.setdefault("api_key", api_key)
            # send raw strings: tiktoken token-id inputs are an OpenAI-only extension
            kwargs.setdefault("check_embedding_ctx_length", False)
            super().__init__(**kwargs)

    langchain_openai.OpenAIEmbeddings = OpenAIEmbeddings
    lc_embeddings.OpenAIEmbeddings = OpenAIEmbeddings


_install()
