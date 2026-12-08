#!/usr/bin/env bash
#SBATCH --job-name=uniref50_db
#SBATCH --output=logs/uniref50_db_%j.out
#SBATCH --error=logs/uniref50_db_%j.err
#SBATCH --partition=batch
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Download UniRef50 (current UniProt release) to scratch, verify its MD5 against RELEASE.metalink, and
# build a protein BLAST database for the pssmwt family (featurize.py reads UNIREF50_DB, default
# /scratch/$USER/blastdb/uniref50/uniref50).
set -euo pipefail
module load BLAST+/2.16.0-gompi-2024a

DEST="${DEST:-/scratch/$USER/blastdb/uniref50}"
BASE="https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50"
mkdir -p "$DEST"
cd "$DEST"

wget -q -O RELEASE.metalink "$BASE/RELEASE.metalink"
VERSION=$(grep -o "<version>[^<]*" RELEASE.metalink | head -1 | cut -d'>' -f2)
MD5=$(awk '/name="uniref50.fasta.gz"/{f=1} f && /hash type="md5"/{gsub(/.*">|<.*/, ""); print; exit}' RELEASE.metalink)
echo "UniRef50 release $VERSION, expected md5 $MD5"

wget -c --progress=dot:giga "$BASE/uniref50.fasta.gz"
echo "$MD5  uniref50.fasta.gz" | md5sum -c -

gunzip -c uniref50.fasta.gz > uniref50.fasta
makeblastdb -in uniref50.fasta -dbtype prot -out uniref50 -title "UniRef50 $VERSION" -max_file_sz 4GB
blastdbcmd -db uniref50 -info | head -8
echo "$VERSION" > VERSION
echo "UniRef50 $VERSION BLAST database ready in $DEST"
