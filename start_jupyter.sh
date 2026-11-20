#!/usr/bin/env bash
# Start a Jupyter Notebook server without opening a browser,
# bound to this machine's fully qualified hostname.
set -euo pipefail

# hostname -A can return several names (space-separated, with a trailing space);
# take the first one. Fall back to `hostname -f` if it comes back empty.
IP=$(hostname -A | awk '{print $1}')
if [[ -z "${IP}" ]]; then
    IP=$(hostname -f)
fi

echo "Starting Jupyter Notebook on ${IP} ..."
exec jupyter notebook --no-browser --ip="${IP}" "$@"
