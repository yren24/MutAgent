#!/usr/bin/env bash
#SBATCH --job-name=swissprot
#SBATCH --output=logs/swissprot_%j.out
#SBATCH --error=logs/swissprot_%j.err
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

# Swiss-Prot (current UniProt release) into ~/blastdb/swissprot (or DEST), MD5 checked against RELEASE.metalink when
# it lists the file, then a protein BLAST database for the pssmsp family (featurize.py reads SWISSPROT_DB, default
# ~/blastdb/swissprot/swissprot).
set -euo pipefail
module load BLAST+/2.16.0-gompi-2024a

DEST="${DEST:-$HOME/blastdb/swissprot}"
BASE="https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete"
mkdir -p "$DEST"
pushd "$DEST" >/dev/null
wget -q -O RELEASE.metalink "$BASE/RELEASE.metalink" || true
MD5=$(awk '/name="uniprot_sprot.fasta.gz"/{f=1} f && /hash type="md5"/{gsub(/.*">|<.*/, ""); print; exit}' RELEASE.metalink 2>/dev/null || true)
VERSION=$(grep -o "<version>[^<]*" RELEASE.metalink 2>/dev/null | head -1 | cut -d'>' -f2 || true)
[ -s uniprot_sprot.fasta.gz ] || wget -q -O uniprot_sprot.fasta.gz "$BASE/uniprot_sprot.fasta.gz"
if [ -n "$MD5" ]; then echo "$MD5  uniprot_sprot.fasta.gz" | md5sum -c -; else gzip -t uniprot_sprot.fasta.gz && echo "gzip integrity ok (no MD5 listed)"; fi
ls -l uniprot_sprot.fasta.gz
gunzip -c uniprot_sprot.fasta.gz > uniprot_sprot.fasta
makeblastdb -in uniprot_sprot.fasta -dbtype prot -out swissprot -title "Swiss-Prot ${VERSION:-current}" >/dev/null
blastdbcmd -db swissprot -info > info.txt   # not piped into head: with pipefail an early-closed pipe fails the job
head -6 info.txt
echo "${VERSION:-unknown}" > VERSION
popd >/dev/null
