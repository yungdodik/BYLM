import os
import re
import json
import shutil
from datetime import datetime
from pathlib import Path

from config import PROJECTS_FILE, USER_DATA_DIR
from backend.project import Project

DEFS_TEMPLATE = '''\
"""
Project definitions file.
Define your model, tokenizer, optimizer, loss function, and datasets here.
"""

model = None
tokenizer = None
optimizer = None
loss_fn = None
data_train = None
data_val = None
'''


class ProjectManager:
    def __init__(self):
        """Initialize ProjectManager with user data directory"""
        self.projects_dir = USER_DATA_DIR / 'projects'
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def create_project(self, project_name: str) -> str:
        """
        Create a new project directory structure and updates the projects list

        Args:
            project_name: Name of the project
            base_dir: Base directory for all projects

        Returns:
            Path to created project directory
        """
        val = self.validate_project_name(project_name)
        if not val[0]:
            raise ValueError(f"{val[1]}")

        try:
            project_dir = str(self.projects_dir / project_name)
            project = Project(project_dir)

            for folder in (project.datasets_dir, project.tokenizer_dir,
                           project.checkpoints_dir, project.logs_dir):
                folder.mkdir(parents=True, exist_ok=True)

            project.write_config({
                'project_name': project_name,
                'created': datetime.now().isoformat(),
                'last_checkpoint': 0,
            })
            with open(project.defs_file, 'w') as f:
                f.write(DEFS_TEMPLATE)

            projects = {}
            if PROJECTS_FILE.exists():
                with open(PROJECTS_FILE, 'r') as f:
                    projects = json.load(f)

            projects[project_name] = project_dir

            with open(PROJECTS_FILE, 'w') as f:
                json.dump(projects, f, indent=2)

            return project_dir

        except Exception as e:
            if os.path.exists(project_dir):
                shutil.rmtree(project_dir)
            raise RuntimeError(f"Failed to create project: {e}")

    def save_project_config(self, project_dir: str, config: dict):
        """Save project configuration to disk"""
        try:
            Project(project_dir).write_config(config)
        except Exception as e:
            raise RuntimeError(f"Failed to save config: {e}")

    def list_projects(self) -> dict:
        """List all available projects"""
        if not PROJECTS_FILE.exists():
            return {}

        try:
            with open(PROJECTS_FILE, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"Warning: Corrupted projects file")
            return {}
        except Exception as e:
            print(f"Error loading projects: {e}")
            return {}

    def delete_project(self, project_name: str, confirm: bool = True) -> bool:
        """Delete a project and all its files"""
        if not PROJECTS_FILE.exists():
            return False

        try:
            with open(PROJECTS_FILE, 'r') as f:
                projects = json.load(f)
        except:
            return False

        if project_name not in projects:
            raise ValueError(f"Project '{project_name}' not found")

        project_dir = projects[project_name]

        if not os.path.exists(project_dir):
            print(f"Warning: Project directory doesn't exist: {project_dir}")

            del projects[project_name]
            with open(PROJECTS_FILE, 'w') as f:
                json.dump(projects, f, indent=2)
            return True

        if confirm:
            try:
                shutil.rmtree(project_dir)

                del projects[project_name]

                with open(PROJECTS_FILE, 'w') as f:
                    json.dump(projects, f, indent=2)

                print(f"Deleted project: {project_name}")
                return True

            except Exception as e:
                return False

    def rename_project(self, old_name: str, new_name: str) -> str:
        """Rename a project: move its folder, update the projects.json registry
        and the project's config.json.

        Returns the new project path. Raises ValueError on invalid/duplicate name
        or a missing source project.
        """
        ok, msg = self.validate_project_name(new_name)
        if not ok:
            raise ValueError(msg)

        projects = self.list_projects()
        if old_name not in projects:
            raise ValueError(f"Project '{old_name}' not found")

        old_dir = Path(projects[old_name])
        new_dir = old_dir.parent / new_name
        if new_dir.exists():
            raise ValueError(f"A folder named '{new_name}' already exists")

        shutil.move(str(old_dir), str(new_dir))

        # Rewrite the registry (drop old key, add new -> new path).
        del projects[old_name]
        projects[new_name] = str(new_dir)
        with open(PROJECTS_FILE, 'w') as f:
            json.dump(projects, f, indent=2)

        # Keep config.json's project_name in sync (best-effort).
        try:
            Project(new_dir).update_config({'project_name': new_name})
        except Exception:
            pass

        return str(new_dir)

    def validate_project_name(self, name: str) -> tuple[bool, str]:
        """Validate project name (no special chars, not empty, etc.)"""
        return validate_project_name(name)


def validate_project_name(name: str) -> tuple[bool, str]:
    """Validate project name (no special chars, not empty, etc.).

    Module-level so callers that only need the ANSWER (the wizard's gating
    rules) don't have to construct a ProjectManager, whose __init__ creates the
    user-data directory.
    """
    projects = {}
    if PROJECTS_FILE.exists():
        with open(PROJECTS_FILE, 'r') as f:
            projects = json.load(f)

    if name in projects.keys():
        return False, 'Project with this name has already been created'

    if not name or not name.strip():
        return False, 'Invalid project name'

    if len(name) < 1 or len(name) > 100:
        return False, 'Invalid project name'

    pattern = r'^[a-zA-Z0-9_-]+$'

    if not re.match(pattern, name):
        return False, 'Invalid project name'

    return True, 'Name is valid'