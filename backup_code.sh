#!/bin/bash

# Create a backup directory with timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BACKUP_DIR="backup_$TIMESTAMP"

echo "Creating backup in $BACKUP_DIR..."
mkdir -p "$BACKUP_DIR"

# Copy all files except the backup directory itself and git files
rsync -av --exclude="$BACKUP_DIR" --exclude=".git" . "$BACKUP_DIR"

# Verify backup
echo "Verifying backup..."
BACKUP_FILE_COUNT=$(find "$BACKUP_DIR" -type f | wc -l)
ORIGINAL_FILE_COUNT=$(find . -type f -not -path "./backup_*/*" -not -path "./.git/*" | wc -l)

echo "Original files: $ORIGINAL_FILE_COUNT"
echo "Backed up files: $BACKUP_FILE_COUNT"

if [ $BACKUP_FILE_COUNT -ge $ORIGINAL_FILE_COUNT ]; then
    echo "Backup completed successfully! Files saved to $BACKUP_DIR/"
else
    echo "Warning: Backup file count doesn't match original. Please check the backup."
fi 