/* Minimal accessible mobile navigation toggle */
(() => {
  const toggle = document.querySelector(".menu-toggle");
  const navList = document.getElementById("primary-nav-list");
  if (!toggle || !navList) return;

  const setOpen = (open) => {
    navList.classList.toggle("is-open", open);
    toggle.setAttribute("aria-expanded", String(open));
  };

  toggle.addEventListener("click", () => {
    setOpen(!navList.classList.contains("is-open"));
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && navList.classList.contains("is-open")) {
      setOpen(false);
      toggle.focus();
    }
  });

  navList.addEventListener("click", (event) => {
    if (event.target.closest("a") && navList.classList.contains("is-open")) {
      setOpen(false);
    }
  });
})();
